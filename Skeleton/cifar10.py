import os
import pandas as pd
import numpy as np
from PIL import Image, ImageOps
import torch
from torch.utils.data import Dataset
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
    def __init__(self, kind):
        """
        Initializes the CIFAR10 dataset.

        Args:
            kind (str): Indicates whether to load 'train' or 'test' data.

        Raises:
            ValueError: If `kind` is not 'train' or 'test'.
        """
        if kind not in ['train', 'test']:
            raise ValueError("kind must be 'train' or 'test'")
        
        self.transform = kind == 'train'  # Apply transformations only for training data
        self.img_dir = f'./Data/CIFAR10/{kind}'
        self.img_label = pd.read_csv(f'./Data/CIFAR10/{kind}_labels.csv')

        self.images = []
        for idx in range(len(self.img_label)):
            img_name = os.path.join(self.img_dir, self.img_label.iloc[idx, 0])  # Get the image path
            image = Image.open(img_name)  # Open the image
            self.images.append(image)  # Store the image in memory

        self.labels = self.img_label
        self.kind = kind

    def random_horizontal_flip(self, image, p=0.5):
        """Applies random horizontal flip to the image with a given probability."""
        if random.random() < p:
            image = ImageOps.mirror(image)
        return image

    def random_crop(self, image, crop_size=(32, 32), padding=4):
        """Applies random cropping to the image with optional padding."""
        padded_image = ImageOps.expand(image, border=padding, fill=0)
        width, height = padded_image.size
        top = random.randint(0, height - crop_size[1])
        left = random.randint(0, width - crop_size[0])
        image = padded_image.crop((left, top, left + crop_size[0], top + crop_size[1]))
        return image

    def normalize(self, image_array):
        """
        Normalizes the image array to have mean 0 and standard deviation 1.

        Args:
            image_array (np.ndarray): The image array to normalize.

        Returns:
            np.ndarray: Normalized image array.
        """
        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        return (image_array - mean) / std

    def __getitem__(self, idx):
        """
        Retrieves the image and label at the specified index.

        Args:
            idx (int): Index of the data item.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Tuple containing the image tensor (C, H, W) and the label tensor.
        """
        image = self.images[idx].convert("RGB")  # Ensure image is in RGB mode
        label = self.img_label.iloc[idx, 1]

        if self.transform:
            # Apply random transformations
            image = self.random_horizontal_flip(image)
            image = self.random_crop(image)

        # Convert image to numpy array and normalize
        image_array = np.array(image) / 255.0  # Normalize to [0, 1]
        image_array = self.normalize(image_array)  # Apply normalization
        image_tensor = torch.tensor(image_array, dtype=torch.float32)

        return image_tensor.permute(2, 0, 1), torch.tensor(label, dtype=torch.long)  # Convert label to tensor

    def __len__(self):
        """Returns the total number of samples in the dataset."""
        return len(self.img_label)