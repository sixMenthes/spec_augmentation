from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import train_test_split
import torchaudio
import torch
import pandas as pd
import numpy as np
import os
import random
class AudioDataset(Dataset):
    def __init__(self, csv_file, sample_rate=16000, augmentation="specAugment",
                 formant_dict="/srv/storage/idmctallab@storage1.nancy.grid5000.fr/guess_datasets/jan7/bandwidths.pth",
                 formants_masked=("f1", "f2"), percent_masked=0.2, split="train", 
                 test_size=0.2, random_state=42, test_indices=None):
        """
        :param csv_file: Path to the dataset CSV file.
        :param sample_rate: Target sample rate for audio.
        :param augmentation: Data augmentation method to use.
        :param formant_dict: Path to the formant dictionary file.
        :param formants_masked: List of formants to be masked.
        :param percent_masked: Percentage of the spectrogram to mask.
        :param split: "train" or "test", determines which split to use.
        :param test_size: Fraction of the data to use for testing.
        :param random_state: Seed for reproducibility in train-test split.
        :param test_indices: Optional list of indices for the test set.
        """
        self.sample_rate = sample_rate
        self.augmentation = augmentation
        self.split = split

        self.mel_config = {
            'sample_rate': self.sample_rate,
            'n_fft': 1024,
            'hop_length': 512,
            'n_mels': 188,
            'f_min': 0,  
            'f_max': self.sample_rate // 2 
        }
        self.mel_transform = torchaudio.transforms.MelSpectrogram(**self.mel_config)
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB(stype='power')

        # Load the dataset
        df = pd.read_csv(csv_file)
        
        if test_indices is not None:
            train_indices = [i for i in range(len(df)) if i not in test_indices]
            train_df = df.iloc[train_indices]
            test_df = df.iloc[test_indices]
        else:
            train_df, test_df = train_test_split(df, test_size=test_size, 
                                                 random_state=random_state, 
                                                 stratify=df["accents"])
        
        self.df = train_df if self.split == "train" else test_df

        self.class_labels = sorted(self.df["accents"].unique())
        self.class_to_index = {label: idx for idx, label in enumerate(self.class_labels)}
        self.formant_dict = torch.load(formant_dict)
        self.formants_masked = formants_masked
        self.percent_masked = percent_masked

    def time_to_frame(self, time, sample_rate, hop_length):
        return int(time * sample_rate / hop_length)
    
    def hz_to_mel(self, freq):
        try:
            # Check for negative or zero frequency
            if freq <= 0:
                return 0
            return 2595 * np.log10(1 + freq / 700)
        except:
            # Return 0 for any problematic values
            return 0

    def mel_to_bin(self, mel, n_mels, sample_rate, f_min, f_max, n_fft, hop_length):
        try:
            mel_min = self.hz_to_mel(f_min)
            f_max = sample_rate // 2
            mel_max = self.hz_to_mel(f_max)
            
            # Check for invalid values
            if np.isnan(mel) or np.isnan(mel_min) or np.isnan(mel_max):
                return 0
                
            if (mel_max - mel_min) == 0:
                return 0
                
            mel_bin = int((mel - mel_min) / (mel_max - mel_min) * n_mels)
            return np.clip(mel_bin, 0, n_mels - 1)
        except:
            # Return 0 for any problematic values
            return 0

    def formantMask(self, log_mel_spec, file_path):
        try:
            file_name, _ = os.path.splitext(os.path.basename(file_path))
            
            if not(file_name in self.formant_dict.keys()):
                print(f"Warning: File {file_name} not found in formant dictionary. Falling back to random masking.")
                # Use specAugment-like masking as fallback
                return self.specAugment(log_mel_spec)
            
            mel_masked_spec = log_mel_spec.clone()
            formants = self.formant_dict[file_name]
            perc_masked = 0

            available_times = list(formants.keys())

            while (perc_masked < self.percent_masked) and available_times:
                random_time = random.choice(available_times)
                available_times.remove(random_time)
                bandwidths = formants[random_time]

                start_time, stop_time = random_time

                if (start_time < 6):
                    start_frame = self.time_to_frame(start_time, self.mel_config['sample_rate'], self.mel_config['hop_length'])
                    stop_frame = (self.time_to_frame(stop_time, self.mel_config['sample_rate'], self.mel_config['hop_length']) if stop_time < 6 else 185)

                    for name, bounds in bandwidths.items():
                        try:
                            if (len(bounds) == 2) and (name in self.formants_masked):
                                lower_freq, upper_freq = bounds

                                # Skip invalid frequency values
                                if lower_freq <= 0 or upper_freq <= 0:
                                    continue

                                lower_mel = self.hz_to_mel(lower_freq)
                                upper_mel = self.hz_to_mel(upper_freq)
                                
                                # Skip if mel values are invalid
                                if np.isnan(lower_mel) or np.isnan(upper_mel):
                                    continue
                                    
                                lower_bin = self.mel_to_bin(lower_mel, **self.mel_config)
                                upper_bin = self.mel_to_bin(upper_mel, **self.mel_config)

                                if len(mel_masked_spec.shape) == 3:
                                    slice_shape = mel_masked_spec[:, lower_bin:upper_bin, start_frame:stop_frame].shape
                                    col_to_zero = slice_shape[1]
                                    row_to_zero = slice_shape[2]
                                    mel_masked_spec[:, lower_bin:upper_bin, start_frame:stop_frame] = 0
                                else:
                                    slice_shape = mel_masked_spec[lower_bin:upper_bin, start_frame:stop_frame].shape
                                    col_to_zero = slice_shape[0]
                                    row_to_zero = slice_shape[1]
                                    mel_masked_spec[lower_bin:upper_bin, start_frame:stop_frame] = 0

                                perc_masked += col_to_zero*row_to_zero/34968
                        except:
                            continue

            return mel_masked_spec
        
        except Exception as e:
            print(f"Error in formantMask for file {file_path}: {str(e)}")
            # Fallback to specAugment-like masking in case of any error
            return self.specAugment(log_mel_spec)


    def specAugment(self, log_mel_spec):
        # Get the last two dimensions if tensor has more than 2 dimensions
        if len(log_mel_spec.shape) > 2:
            num_freq_bins = log_mel_spec.shape[-2]
            num_time_frames = log_mel_spec.shape[-1]
        else:
            num_freq_bins, num_time_frames = log_mel_spec.shape

        freq_mask_size = int(self.percent_masked * num_freq_bins)
        time_mask_size = int(self.percent_masked * num_time_frames)

        if freq_mask_size > 0:
            start_freq = np.random.randint(0, num_freq_bins - freq_mask_size)
            log_mel_spec[..., start_freq:start_freq + freq_mask_size, :] = 0

        if time_mask_size > 0:
            start_time = np.random.randint(0, num_time_frames - time_mask_size)
            log_mel_spec[..., :, start_time:start_time + time_mask_size] = 0

        return log_mel_spec
    
    def one_hot_encode(self, class_label):
        index = self.class_to_index[class_label]
        one_hot = torch.nn.functional.one_hot(torch.tensor(index), num_classes=len(self.class_labels))
        return one_hot

    def __getitem__(self, index):
        row = self.df.iloc[index]
        file_path = row["path"]
        waveform, sr = torchaudio.load(file_path)
        waveform = (waveform - waveform.mean())

        log_mel_spec = self.to_spec(waveform, sr)

        if self.augmentation == "specAugment":
            log_mel_spec = self.specAugment(log_mel_spec)
        if self.augmentation == "formantMask":
            log_mel_spec = self.formantMask(log_mel_spec, file_path)

        # Add channel dimension and set requires_grad
        log_mel_spec = log_mel_spec.unsqueeze(0)

        class_label = row["accents"]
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
        return len(self.df)
