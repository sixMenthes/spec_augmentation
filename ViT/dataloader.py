import os
import csv
import torchaudio
from torch.utils.data import Dataset
import torch
import numpy as np




class AudioDataset(Dataset): 
    """
    Index(['path', 'client_id', 'accents', 'sentence', 'sentence_id', 'age',
       'gender', 'up_votes', 'down_votes', 'duration[ms]', 'format'],
      dtype='object')

    """
    def __init__(self, dataset_path='/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/cv/cv-corpus-19.0-2024-09-13/en/clips', \
                 csv_file='/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/both_balanced_dataset.csv', \
                    sample_rate=16000, augmentation=False):
        
        self.dataset_path = dataset_path
        self.csv = csv_file
                
        self.sample_rate = sample_rate
        self.augmentation = augmentation

        self.mel_config = {
            'sample_rate': self.sample_rate,
            'n_fft': 1024,
            'hop_length': 512,
            'n_mels': 188
        }
        self.mel_transform = torchaudio.transforms.MelSpectrogram(**self.mel_config)
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype='power')

        with open(self.csv, "r") as csv_file:
            walker = csv.reader(csv_file, delimiter=",")
            self.header = next(walker)
            self.walker = list(walker)

        self.class_labels = list(set(row[-2] for row in self.walker))  # Assuming accents are in the 2nd column
        self.class_to_index = {label: idx for idx, label in enumerate(self.class_labels)}

    def set_augmentation(self, value=False):
        self.augmentation = False


    def specAugment(self, log_mel_spec):
        rand_num_frame_freq = np.random.randint(0, 5)
        if rand_num_frame_freq > 0:
            start_frame = np.random.randint(0, 79 - rand_num_frame_freq)
            log_mel_spec[start_frame:start_frame + rand_num_frame_freq, :] = 0

        rand_num_frame_time = np.random.randint(0, 5)
        if rand_num_frame_time > 0:
            start_frame = np.random.randint(0, 79 - rand_num_frame_freq)
            log_mel_spec[:, start_frame: start_frame + rand_num_frame_time] = 0

        return log_mel_spec
    
    def one_hot_encode(self, class_label):
        index = self.class_to_index[class_label]
        one_hot = torch.nn.functional.one_hot(torch.tensor(index), num_classes=len(self.class_labels))
        return one_hot
    


    def __getitem__(self, index):
        
        file_path = os.path.join(self.dataset_path, self.walker[index][0])
        file_metadata = dict(zip(self.header[1:], self.walker[index][1:]))
 
        waveform, sr = torchaudio.load(file_path)
        waveform = (waveform - waveform.mean())

        log_mel_spec = self.to_spec(waveform, sr)
     
        if self.augmentation:
            log_mel_spec = self.specAugment(log_mel_spec)

        class_label = file_metadata["accents"]  # Replace with the actual key for accents
        one_hot_label = self.one_hot_encode(class_label)


        return log_mel_spec, one_hot_label
    
    def to_spec(self, waveform, sr):

        if sr != self.sample_rate:
            resample_fn = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resample_fn(waveform)
        
        max_length = 6 * self.sample_rate 

        if waveform.size(1) < max_length:  
            padding = max_length - waveform.size(1)
            waveform = torch.nn.functional.pad(waveform, (0, padding))
        else:  
            waveform = waveform[:, :max_length]
        
        mel_spec = self.mel_transform(waveform)
        mel_spec_db = self.amplitude_to_db(mel_spec)

        return mel_spec_db
    
    def __len__(self):
        return len(self.walker)
