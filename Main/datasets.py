import os
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import random


class CIFAR10(Dataset):
    """
    A PyTorch Dataset class for loading the CIFAR-10 dataset.

    Attributes:
        transform (bool): Indicates whether to apply transformations (data augmentation) for training data.
        img_dir (str): Directory path to the images.
        img_label (pd.DataFrame): DataFrame containing image filenames and labels.
        images (list): List of loaded images.
        labels (pd.Series): Series of labels corresponding to the images.
        kind (str): Indicates if the dataset is for 'train' or 'test'.
    """
    def __init__(self, kind, resize=32):
        """
        Initializes the CIFAR10 dataset.

        Args:
            kind (str): Indicates whether to load 'train' or 'test' data.

        Raises:
            ValueError: If `kind` is not 'train' or 'test'.
        """
        super().__init__()
        self.dir='/home/ida01/ew2218/delta/Data/CIFAR10'
        
        if kind not in ['train', 'test']:
            raise ValueError("kind must be 'train' or 'test'")
        
        self.img_dir = f'{self.dir}/{kind}'
        self.img_label = pd.read_csv(f'{self.dir}/{kind}_labels.csv')

        self.images = []
        for idx in range(len(self.img_label)):
            img_name = os.path.join(self.img_dir, self.img_label.iloc[idx, 0])  # Get the image path
            image = Image.open(img_name)  # Open the image
            self.images.append(image)  # Store the image in memory

        self.labels = self.img_label

        normalize = transforms.Normalize(
            mean=[0.4914, 0.4822, 0.4465],
            std=[0.2023, 0.1994, 0.2010]
        )

        self.transform = transforms.Compose([
                    transforms.Resize((resize, resize)),
                    transforms.RandomHorizontalFlip() if kind == 'train' else transforms.Lambda(lambda x: x),
                    transforms.ToTensor(),
                    normalize
                ])

    def __getitem__(self, idx):
        """
        Retrieves the image and label at the specified index.

        Args:
            idx (int): Index of the data item.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tuple containing the image tensor (C, H, W) and the label tensor.
        """
        image = self.transform(self.images[idx].convert("RGB"))
        label = self.img_label.iloc[idx, 1]
        return image, label

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.img_label)
    
class CIFAR100(Dataset):
    """
    A PyTorch Dataset class for loading the CIFAR-100 dataset.

    Attributes:
        transform (bool): Indicates whether to apply transformations (data augmentation) for training data.
        img_dir (str): Directory path to the images.
        img_label (pd.DataFrame): DataFrame containing image filenames and labels.
        images (list): List of loaded images.
        labels (pd.Series): Series of labels corresponding to the images.
        kind (str): Indicates if the dataset is for 'train' or 'test'.
    """
    def __init__(self, kind, resize=32, fine=False):
        """
        Initializes the CIFAR100 dataset.

        Args:
            kind (str): Indicates whether to load 'train' or 'test' data.

        Raises:
            ValueError: If `kind` is not 'train' or 'test'.
        """
        super().__init__()
        self.dir='/home/ida01/ew2218/delta/Data/CIFAR100'
        
        if kind not in ['train', 'test']:
            raise ValueError("kind must be 'train' or 'test'")
        
        self.img_dir = f'{self.dir}/{kind}'
        
        if fine:
            self.img_label = pd.read_csv(f'{self.dir}/{kind}_labels.csv').iloc[:, 1]
        else:
            self.img_label = pd.read_csv(f'{self.dir}/{kind}_labels.csv').iloc[:, 2]
        

        self.images = []
        for idx in range(len(self.img_label)):
            img_name = os.path.join(self.img_dir, self.img_label.iloc[idx, 0])  # Get the image path
            image = Image.open(img_name)  # Open the image
            self.images.append(image)  # Store the image in memory

        self.labels = self.img_label

        normalize = transforms.Normalize(
            mean=[0.5071, 0.4865, 0.4408], 
            std=[0.2675, 0.2565, 0.2761]
        )

        self.transform = transforms.Compose([
                    transforms.Resize((resize, resize)),
                    transforms.RandomHorizontalFlip() if kind == 'train' else transforms.Lambda(lambda x: x),
                    transforms.ToTensor(),
                    normalize
                ])

    def __getitem__(self, idx):
        """
        Retrieves the image and label at the specified index.

        Args:
            idx (int): Index of the data item.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tuple containing the image tensor (C, H, W) and the label tensor.
        """
        image = self.transform(self.images[idx].convert("RGB"))
        label = self.img_label.iloc[idx]
        return image, label

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.img_label)
    
if __name__  == "__main__":
    print(CIFAR10('train').labels.iloc[0])