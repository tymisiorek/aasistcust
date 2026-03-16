import numpy as np
import soundfile as sf
import torch
from torch import Tensor
from torch.utils.data import Dataset


def pad(x, max_len=64600):
    x_len = x.shape[0]
    if x_len >= max_len:
        return x[:max_len]
    num_repeats = int(max_len / x_len) + 1
    padded_x = np.tile(x, (1, num_repeats))[:, :max_len][0]
    return padded_x


class Dataset_Custom(Dataset):
    def __init__(self, file_paths, cut=64600):
        """file_paths: list of absolute/relative paths to audio files"""
        self.file_paths = file_paths
        self.cut = cut

    def __len__(self):
        return len(self.file_paths)

    def __getitem__(self, index):
        path = self.file_paths[index]
        X, _ = sf.read(path)
        if X.ndim > 1:
            X = X[:, 0]  # take first channel if stereo
        X_pad = pad(X, self.cut)
        x_inp = Tensor(X_pad)
        return x_inp, path