import os
import pandas as pd
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import KFold

class CIFAR10(Dataset):
    def __init__(self, kind):
        if kind in ['train']:
            self.img_dir = '/home/ida01/ew2218/delta/Data/CIFAR10/train'
            self.img_label = pd.read_csv('/home/ida01/ew2218/delta/Data/CIFAR10/train_labels.csv')
        elif kind in ['test']:
            self.img_dir = '/home/ida01/ew2218/delta/Data/CIFAR10/test'
            self.img_label = pd.read_csv('/home/ida01/ew2218/delta/Data/CIFAR10/test_labels.csv')

        self.images = []
        for idx in range(len(self.img_label)):
            img_name = os.path.join(self.img_dir, self.img_label.iloc[idx, 0])  # Get the image path
            image = Image.open(img_name)  # Open the image
            self.images.append(image)  # Store the image in memory

        self.labels = self.img_label
        self.mean, self.std = self.calculate_mean_std()

    def calculate_mean_std(self):
        mean = np.zeros(3)
        std = np.zeros(3) 
        for img in self.images:
            img_array = np.array(img) / 255.0  # Convert to numpy array and normalize to [0, 1]
            mean += img_array.mean(axis=(0, 1))  # Mean for each channel
            std += img_array.std(axis=(0, 1))    # Std for each channel
        mean /= len(self.images)
        std /= len(self.images)
        return mean, std
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.img_label.iloc[idx, 1]

        image_array = np.array(image) / 255.0  # Normalize to [0, 1]
        image_array = (image_array - self.mean) / self.std
        image_tensor = torch.tensor(image_array, dtype=torch.float32)

        return image_tensor.permute(2, 0, 1), label  # Change shape to (C, H, W)

    def __len__(self):
        return len(self.img_label)

# def KFoldDataloaders(k=5, batch_size=32, seed=42):
#     main_dataset = CIFAR10(kind='train')
#     test_dataset = CIFAR10(kind='test')

#     test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

#     kf = KFold(n_splits=k, shuffle=True, random_state=seed)
    
#     for (train_idx, valid_idx) in kf.split(main_dataset.img_label):
#         train_subset = Subset(main_dataset, train_idx)
#         valid_subset = Subset(main_dataset, valid_idx)
        
#         train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True)
#         valid_loader = DataLoader(valid_subset, batch_size=batch_size, shuffle=False)

#         yield train_loader, valid_loader, test_loader

if __name__ == "__main__":
    print(len(CIFAR10(kind='train')))
    print(len(CIFAR10(kind='valid')))
    print(len(CIFAR10(kind='test')))