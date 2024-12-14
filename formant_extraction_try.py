import pandas as pd
pd.options.mode.copy_on_write = True
import os, logging, argparse, time
from praatio import textgrid
import parselmouth as psm
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
import torch

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# List of IPA vowel symbols
target_vowels = [
    'i', 'y', 'ɪ', 'ʏ', 'ɐ', 'a', 'ɑ', 'ɒ', 'ɯ', 'u',  'ʊ'
]

# Helper function to check if a label contains any IPA vowel symbol
def contains_vowel(label):
    return any(vowel in label for vowel in target_vowels)


# Helper function to process a single TextGrid file
def process_textgrid_file(tg_file, snd_file):

    results = dict()    


    # tg_path = os.path.join(tg_dir, tg_file)
    # tg_name = os.path.basename(tg_file)
    # file_id, _ = os.path.splitext(tg_name)
    # snd_name = file_id + '.mp3'
    # snd_file = os.path.join(snd_dir, snd_name)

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

