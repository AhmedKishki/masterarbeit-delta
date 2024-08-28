import pandas as pd
import torch
from torch.utils.data import DataLoader, random_split, TensorDataset

data = pd.read_csv('/home/ida01/ew2218/delta/DATA/position_detection.csv', index_col=0)
df = data.sample(frac=1).reset_index(drop=True)
target_cols = ['Z-Axis_MisAlign (mm)', 'X-Axis_MisAlign (mm)']
readings_cols = ['Ch 1 Pk-Pk', 'Ch 2 Pk-Pk', 'Ch 3 Pk-Pk', 'Ch 4 Pk-Pk', 'Ch 1 Phase (rad)', 'Ch 2 Phase (rad)', 'Ch 3 Phase (rad)', 'Ch 4 Phase (rad)']
targets = data[target_cols].to_numpy()
readings = data[readings_cols].to_numpy()

# Assuming `X` and `y` are your features and targets
X = torch.tensor(readings, dtype=torch.float32)
y = torch.tensor(targets, dtype=torch.float32)

# Normalize features and targets
X_mean = X.mean(dim=0, keepdim=True)
X_std = X.std(dim=0, keepdim=True)
y_mean = y.mean(dim=0, keepdim=True)
y_std = y.std(dim=0, keepdim=True)

X_norm = (X - X_mean) / X_std
y_norm = (y - y_mean) / y_std

# Create dataset
dataset = TensorDataset(X_norm, y_norm)

# Split into train, validation, and test sets
total_size = len(dataset)
train_size = int(total_size * 0.8)
valid_size = int(total_size * 0.1)  # 10% for validation
test_size = total_size - train_size - valid_size

def get_dataloaders():

    trainset, validset, testset = random_split(dataset, [train_size, valid_size, test_size])

    # Create DataLoaders
    train_loader = DataLoader(trainset, batch_size=8, shuffle=True, drop_last=True)
    valid_loader = DataLoader(validset, batch_size=8, shuffle=False)
    test_loader = DataLoader(testset, batch_size=8, shuffle=False)

    return train_loader, valid_loader, test_loader