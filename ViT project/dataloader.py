import copy
import os
import numpy as np
import torch
import torchaudio
from torch.utils.data import Dataset
from torchaudio.transforms import Resample
from torchaudio import transforms


class CustomDataset(Dataset):
    def __init__(self, min_samples, max_samples):
        self.root = "INSERT/URL/HERE"
        self.data = []
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.nb_spk = 0
        self.get_paths()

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

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        spec_path, class_id = self.data[idx]
        log_mel_spec = torch.load(spec_path)
        log_mel_spec += 1
        log_mel_spec = torch.log(log_mel_spec)
        min_value = torch.min(log_mel_spec)
        max_value = torch.max(log_mel_spec)
        log_mel_spec -= min_value
        log_mel_spec /= max_value - min_value
        class_id = torch.tensor(class_id)
        log_mel_spec = self.specAugment(log_mel_spec)

        return torch.unsqueeze(log_mel_spec, 0), class_id#, spec_path

    def get_paths(self):
        nb_classes = 2880 #2880
        for index_class in range(nb_classes):
            samples = [f for f in os.listdir(f'{self.root}train2/{index_class}')
                              if f.endswith('.pt') and os.path.isfile(
                    os.path.join(f'{self.root}train2/{index_class}', f))]

            if len(samples) > self.min_samples:

                for sample_index in range(min(self.max_samples, len(samples))):
                    self.data.append((f'{self.root}train2/{index_class}/{samples[sample_index]}', copy.copy(self.nb_spk)))

                self.nb_spk += 1

            if index_class == 0:

                for sample_index in range(min(self.max_samples, len(samples))):
                    self.data.append((f'{self.root}train2/{index_class}/{samples[sample_index]}', copy.copy(self.nb_spk)))

                self.nb_spk += 1

        print("Number of speakers: ", self.nb_spk, "Dataset size: ", len(self.data))


class TestDataset(Dataset):
    def __init__(self, min_samples, max_samples, nb_sample_per_class):
        self.root = "INSERT/URL/HERE"
        self.data = []
        self.min_samples = min_samples
        self.max_samples = max_samples
        self.nb_sample_per_class = nb_sample_per_class
        self.nb_spk = 0
        self.get_paths()

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        spec_path, class_id = self.data[idx]
        log_mel_spec = torch.load(spec_path)
        log_mel_spec += 1
        log_mel_spec = torch.log(log_mel_spec)
        min_value = torch.min(log_mel_spec)
        max_value = torch.max(log_mel_spec)
        log_mel_spec -= min_value
        log_mel_spec /= max_value - min_value
        class_id = torch.tensor(class_id)

        return torch.unsqueeze(log_mel_spec, 0), class_id

    def get_paths(self):
        nb_classes = 2880 #2880
        for index_class in range(0, nb_classes):

            samples = [f for f in os.listdir(f'{self.root}train2/{index_class}')
                              if f.endswith('.pt') and os.path.isfile(
                    os.path.join(f'{self.root}train2/{index_class}', f))]

            if len(samples) > self.min_samples and len(samples) < self.max_samples:

                for sample_index in range(self.nb_sample_per_class):
                    self.data.append((f'{self.root}train2/{index_class}/{samples[sample_index]}', copy.copy(self.nb_spk)))

                self.nb_spk += 1

        print("Number of speakers: ", self.nb_spk, "Dataset size: ", len(self.data))


