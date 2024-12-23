from multiprocessing import Pool, cpu_count
import os
import shutil
import csv
import re
from tqdm import tqdm
from pydub import AudioSegment

root_directory = '/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/MFA_DATA'
cv_name_regex = re.compile(r"common_.+")
afri_name_regex = re.compile(r"\w+\.wav")


def copy_file(source_path, destination_path):
    try:
        shutil.copy(source_path, destination_path)
    except Exception as e:
        print(f"Failed to copy file: {e}")

def convert_mp3_to_wav(source_path, destination_path):
    try:
        audio = AudioSegment.from_mp3(source_path)
        audio = audio.set_frame_rate(16000)
        audio = audio.set_sample_width(2)
        audio.export(destination_path, format="wav")
    except Exception as e:
        print(f"Failed to convert file: {e}")

def create_lab(path_to_wav, sentence):
    path_to_lab = path_to_wav.replace(".wav", ".lab")
    if not os.path.exists(path_to_lab):
        with open(path_to_lab, "w") as f:
            f.write(sentence)


def process_line(line):
    try:
        is_nigerian = (line['accents'] == 'Nigerian')
        accent_directory = os.path.join(root_directory, line['accents'])
        speaker_directory = os.path.join(accent_directory, line['client_id'])
        os.makedirs(speaker_directory, exist_ok=True)


        if is_nigerian:
            match = afri_name_regex.search(line['path'])
            file_name = match.group(0)
            new_path = os.path.join(speaker_directory, file_name)
            if not os.path.exists(new_path):
                copy_file(line['path'], new_path)
        else:
            match = cv_name_regex.search(line['path'])
            file_name = match.group(0)
            new_path = os.path.join(speaker_directory, file_name.replace('.mp3', '.wav'))
            if not os.path.exists(new_path):
                convert_mp3_to_wav(line['path'], new_path)

        create_lab(new_path, line['sentence'])
        line['path'] = new_path
        return line
    except Exception as e:
        print(f"Error processing line: {line}, {e}")
        return None

def organize():
    input_csv_path = '/home/mleonard/definite_csv/undersampled_cvafri_11_10307.csv'
    output_csv_path = '/home/mleonard/definite_csv/undersampled_cvafri_mfa_11_10307.csv'
    output_text_path = '/home/mleonard/literature.txt'

    with open(input_csv_path, 'r', encoding='utf8') as f_in:
        reader = csv.DictReader(f_in, delimiter=',')
        fieldnames = reader.fieldnames
        reader = list(reader)

    print(f"Number of workers = {cpu_count()}")

    with Pool(processes=cpu_count()) as pool:
        results = tqdm(pool.map(process_line, reader))

    with open(output_csv_path, 'w', encoding='utf8') as f_out:
        writer = csv.DictWriter(f_out, fieldnames=fieldnames)
        writer.writeheader()

        for line in filter(None, results):
            writer.writerow(line)

    with open(output_text_path, 'w', encoding='utf8') as l_out:
        for line in filter(None, results):
            l_out.write(f"{line['sentence']}\n")


if __name__ == '__main__':
    organize()
