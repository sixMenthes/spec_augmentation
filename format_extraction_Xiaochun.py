import os, logging, time
from praatio import textgrid
import parselmouth as psm
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch
import csv

"""
IMO the best is to iterate over the csv with the audio paths and check for the TextGrid files on a separate folder. 
Examples of entries in the csv:
path,client_id,sentence,sentence_id,age,gender,up_votes,down_votes,duration[ms],format,country,accents_original,accents
/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/MFA_DATA/Australia/7963691c43c8cc498c58f117527522bf772c76c38530570bc55ef04834f67fb7a9227bd0fa1f13e64e8de1cde6594f3501e172ab86559697c08726cac26f4c6f/common_voice_en_18699249.wav,7963691c43c8cc498c58f117527522bf772c76c38530570bc55ef04834f67fb7a9227bd0fa1f13e64e8de1cde6594f3501e172ab86559697c08726cac26f4c6f,São Tomé is optimistic that significant petroleum discoveries under the exploration licence are forthcoming.,013091b96add8411e36e51238d5d7bd5e0670505ed05d8fa68d23b1885be73cb,teens,,2.0,1.0,9096.0,.mp3,,,Australia
Path to a textgrid file := root_dir/accents/client_id/file_name.TextGrid
/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/mfa_test_output/United_States/fd87da017455f8044a6287781f06dada804dabd57e0da123097dcd0ada08ee9d44a10a69239cfdedaeb0e08c23d6b35a868af30ed57db5619e8ad9457f348cd0/files
"""

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# List of IPA vowel symbols
target_vowels = [
    'i', 'y', 'ɪ', 'ʏ', 'ɐ', 'a', 'ɑ', 'ɒ', 'ɯ', 'u',  'ʊ'
]

# Helper function to check if a label contains any IPA vowel symbol
def contains_vowel(label):
    return any(vowel in label for vowel in target_vowels)

def formant_range(start, stop, formants, label):

    bandwidth_dict = dict() #{f1: (lower_bound, upper_bound), f2:...}
    formant_dict = dict() #{f1: freq, f2:...}

    for i in range(1,6):

        formant_name = f"f{i}"
        mid = (start + (stop - start)) / 2

        bandwidth_start = formants.get_bandwidth_at_time(i, start)
        bandwidth_stop = formants.get_bandwidth_at_time(i, stop)
        bandwidth_mid = formants.get_bandwidth_at_time(i, mid)
        broader_bandwidth = max(bandwidth_start, bandwidth_stop, bandwidth_mid)
        f_mid_value = formants.get_value_at_time(i, mid)
        lower_bound = f_mid_value - broader_bandwidth / 2
        upper_bound = f_mid_value + broader_bandwidth / 2

        if not np.isnan(lower_bound) and not np.isnan(upper_bound):
        
            bandwidth_dict[formant_name] = (lower_bound, upper_bound)
            formant_dict[formant_name] = f_mid_value
    
    formant_dict['vowel'] = label

    return bandwidth_dict, formant_dict

# Helper function to process a single TextGrid file
def process_textgrid_file(tg_file, snd_file):
    results = dict()    

    failed_intervals = 0
    processed_intervals = 0

    if not os.path.exists(snd_file):
        logging.warning(f"Sound file {snd_file} does not exist. Skipping.")
        return results, failed_intervals, processed_intervals

    try:
        tg = textgrid.openTextgrid(tg_file, includeEmptyIntervals=True)
        word_tier = tg.getTier(tg.tierNames[0]) # Get the word tier
        seg_tier = tg.getTier(tg.tierNames[1]) # Get the segment tier

        # Read the sound file
        snd = psm.Sound(snd_file)

        # Get the pitch object
        pitch = snd.to_pitch_ac(time_step=None, pitch_floor=75.0, pitch_ceiling=500.0)
        f0s = pitch.selected_array["frequency"]
        times = pitch.xs()

        # Get the formant object
        formants = snd.to_formant_burg(time_step = None, max_number_of_formants = 5)

        for i in range(len(seg_tier.entries)):
            start, stop, label = seg_tier.entries[i]
            if contains_vowel(label) and label:
                intv_dur = round((stop - start) * 1000)
                if intv_dur >= 30 and (label != 'spn'):
                    
                    word_info = None
                    for word_idx, (word_start, word_stop, word_label) in enumerate(word_tier.entries):
                        if word_start <= start and word_stop >= stop:
                            word_info = (word_label, round((word_stop - word_start) * 1000), word_idx)
                            break
                    
                    if not word_info:
                        logging.warning(f"No matching word found for segment {label} at interval {i}.")
                        continue

                    mid_start = start + (stop - start) * 0.3
                    mid_stop = stop - (stop - start) * 0.3
                    mid_indices = np.where(np.logical_and(times >= mid_start, times <= mid_stop))
                    target_f0s = f0s[mid_indices]
                    valid_f0s = target_f0s[target_f0s > 0]

                    f1_vals = []
                    f2_vals = []
                    f3_vals = []
                    f4_vals = []
                    f5_vals = []
                    for time in times[mid_indices]:
                        f1_value = formants.get_value_at_time(1, time)
                        f2_value = formants.get_value_at_time(2, time)
                        f3_value = formants.get_value_at_time(3, time)
                        f4_value = formants.get_value_at_time(4, time)
                        f5_value = formants.get_value_at_time(5, time)
                        if f1_value is not None and not np.isnan(f1_value):
                            f1_vals.append(f1_value)
                        if f2_value is not None and not np.isnan(f2_value):
                            f2_vals.append(f2_value)
                        if f3_value is not None and not np.isnan(f3_value): 
                            f3_vals.append(f3_value)
                        if f4_value is not None and not np.isnan(f4_value):
                            f4_vals.append(f4_value)
                        if f5_value is not None and not np.isnan(f5_value):
                            f5_vals.append(f5_value)

                    if valid_f0s.size > 0 and f1_vals and f2_vals:
                        mean_f0 = np.nan if valid_f0s.size == 0 else np.mean(valid_f0s)
                        mean_f1 = 'NA' if not f1_vals else np.nanmean(f1_vals)
                        mean_f2 = 'NA' if not f2_vals else np.nanmean(f2_vals)
                        mean_f3 = 'NA' if not f3_vals else np.nanmean(f3_vals)
                        mean_f4 = 'NA' if not f4_vals else np.nanmean(f4_vals)
                        mean_f5 = 'NA' if not f5_vals else np.nanmean(f5_vals)
                        if mean_f0 is not np.nan and not np.isnan(mean_f0) and 75 <= mean_f0 <= 500:
                            f0 = round(mean_f0)
                            f1 = 'NA' if mean_f1 == 'NA' or np.isnan(mean_f1) else round(mean_f1)
                            f2 = 'NA' if mean_f2 == 'NA' or np.isnan(mean_f2) else round(mean_f2)
                            f3 = 'NA' if mean_f3 == 'NA' or np.isnan(mean_f3) else round(mean_f3)
                            f4 = 'NA' if mean_f4 == 'NA' or np.isnan(mean_f4) else round(mean_f4)
                            f5 = 'NA' if mean_f5 == 'NA' or np.isnan(mean_f5) else round (mean_f5)

                            formant_values = {'f0': f0, 'f1': f1, 'f2': f2, 'f3': f3, 'f4': f4, 'f5': f5, 'vowel': label}

                            results[(mid_start, mid_stop)] = formant_values

                            processed_intervals += 1
                    else:
                        failed_intervals += 1
                else:
                    failed_intervals += 1

    except Exception as e:
        logging.error(f"Error processing {tg_file}: {e}")

    return results, failed_intervals, processed_intervals

# Unfinished function
def extract_speaker_and_sample():
    """Extract speaker name and sample ID from the file name."""

    return 'Unknown', 'Unknown'

def calculate_vowel_space(data_dict, output_csv):
    """
    Calculate vowel space for the speaker, sample, and save results to CSV.
    """
    speaker, sample_id = extract_speaker_and_sample()
    records = []
    vowel_space = {}

    for interval, values in data_dict.items():
        if all(k in values for k in ['f1', 'f2']):
            records.append({
                'speaker': speaker,
                'sample_id': sample_id,
                'start': interval[0],
                'stop': interval[1],
                'f0': values['f0'],
                'f1': values['f1'],
                'f2': values['f2'],
                'f3': values.get('f3', 'NA'),
                'f4': values.get('f4', 'NA'),
                'f5': values.get('f5', 'NA'),
                'vowel': values['vowel'],
                'mean_f1': 'NA',  # Placeholder
                'mean_f2': 'NA'   # Placeholder
            })

            # Update vowel space data
            vowel_key = values['vowel']
            if vowel_key not in vowel_space:
                vowel_space[vowel_key] = {'f1': [], 'f2': []}
            vowel_space[vowel_key]['f1'].append(values['f1'])
            vowel_space[vowel_key]['f2'].append(values['f2'])

    # Calculate mean F1 and F2 for each vowel and update records
    for record in records:
        vowel = record['vowel']
        if vowel in vowel_space:
            record['mean_f1'] = np.mean(vowel_space[vowel]['f1'])
            record['mean_f2'] = np.mean(vowel_space[vowel]['f2'])

    # Save detailed results to CSV
    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)
    logging.info(f"Vowel space data saved to {output_csv}")

def main(audio_csv_path, tg_dir, output_dir):
    # Record the start time
    start_time = time.time()

    bandwidths = dict()
    locations = dict()
    failed_intervals = 0
    processed_intervals = 0
    all_results = {}

    with open(audio_csv_path, "r", encoding="utf8") as f_in:
        audio_files = list(csv.DictReader(f_in))

    # Use ProcessPoolExecutor for multi-threading
    futures = []
    with ProcessPoolExecutor(max_workers=4) as executor:
        for line in audio_files:
            audio_path = line['path']
            speaker = line['client_id']
            accent = line['accents']

            file_name, _ = os.path.splitext(os.path.basename(audio_path))
            alignment_path = os.path.join(tg_dir, accent, speaker, file_name + ".TextGrid")

            if not os.path.exists(alignment_path) or not os.path.exists(audio_path):
                logging.warning(f"Skipping missing files: {audio_path}, {alignment_path}")
                continue

            # Submit tasks for processing
            futures.append(executor.submit(process_textgrid_file, alignment_path, audio_path))

        # Collect results as tasks complete
        for future in as_completed(futures):
            try:
                bw, lt, failed, processed = future.result()
                all_results.update(bw)

                # Update bandwidths and locations
                for file_name, data in bw.items():
                    bandwidths[file_name] = data
                    locations[file_name] = lt.get(file_name, {})

                failed_intervals += failed
                processed_intervals += processed

            except Exception as e:
                logging.error(f"Error processing task: {e}")

    # Save bandwidths and locations
    bw_save_path = os.path.join(output_dir, "bandwidths.pth")
    lt_save_path = os.path.join(output_dir, "locations.pth")
    torch.save(bandwidths, bw_save_path)
    torch.save(locations, lt_save_path)

    # Calculate and save vowel space
    vowel_space_csv = os.path.join(output_dir, "vowel_space.csv")
    calculate_vowel_space(all_results, alignment_path, vowel_space_csv)

    # Report the number of processed and failed intervals
    print(f"Number of vowel intervals successfully processed: {processed_intervals}")
    print(f"Number of vowel intervals that failed to yield an F0 value: {failed_intervals}")

    # Record the end time
    end_time = time.time()
    runtime = end_time - start_time
    # Convert the elapsed time to hours, minutes, and seconds
    hours, rem = divmod(runtime, 3600)
    minutes, seconds = divmod(rem, 60)

    # Print the runtime
    print(f"Runtime: {int(hours):02}:{int(minutes):02}:{seconds:.2f}")


if __name__ == "__main__":
    wav_dir = "../"  # Replace with actual directory
    textgrid_dir = "../"  # Replace with actual directory
    output_dir = "./output"  # Replace with actual directory

    main(wav_dir, textgrid_dir, output_dir)
