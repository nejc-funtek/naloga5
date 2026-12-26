import numpy as np
import torch.utils.data as tdata
import os

class DataReader(tdata.Dataset):
    def __init__(self, main_path_to_data, data_info, transform=None):
        """transform: optional callable f(img, n) -> img, applied to each image on loading
        (n is the sample index, useful for reproducible per-image random seeds)."""
        super(DataReader, self).__init__()
        self.data = data_info
        self.num_sample = len(self.data)
        self.main_path_to_data = main_path_to_data
        self.transform = transform

    def __len__(self):
        return self.num_sample
        
    def __getitem__(self, n):  
        filename, label = self.data[n]
        path_to_file = os.path.join(self.main_path_to_data, filename)
        img = np.load(path_to_file)
        if self.transform is not None:
            img = self.transform(img, n).astype(img.dtype)

        return img, np.float32([label])
    