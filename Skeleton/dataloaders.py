from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

def StratifiedKFoldDataloadersClassification(train_dataset, test_dataset, k=5, batch_size=32, seed=42):
    """
    Create stratified K-Fold dataloaders for training and validation.

    Parameters:
    - main_labels (pd.DataFrame): DataFrame containing filenames and labels.
    - train_dataset (Dataset): Dataset for training.
    - test_dataset (Dataset): Dataset for testing.
    - k (int): Number of folds for K-Fold cross-validation.
    - batch_size (int): Batch size for DataLoader.
    - seed (int): Seed for random number generation.

    Yields:
    - train_loader (DataLoader): DataLoader for training data for the current fold.
    - valid_loader (DataLoader): DataLoader for validation data for the current fold.
    - test_loader (DataLoader): DataLoader for test data.
    """
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    X = train_dataset.labels.iloc[:, 0].values
    y = train_dataset.labels.iloc[:, 1].values

    for train_idx, valid_idx in skf.split(X, y):
        train_subset = Subset(train_dataset, train_idx)
        valid_subset = Subset(train_dataset, valid_idx)
        
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=2)
        valid_loader = DataLoader(valid_subset, batch_size=batch_size, shuffle=False, num_workers=2)

        yield train_loader, valid_loader, test_loader

def CIFAR10Loaders(k=5, batch_size=32, seed=42):
    from Data.CIFAR10.data import CIFAR10
    return StratifiedKFoldDataloadersClassification(CIFAR10(kind='train'), CIFAR10(kind='test'), k, batch_size, seed)

def CIFAR10TestLoader():
    from Data.CIFAR10.data import CIFAR10
    return DataLoader(CIFAR10(kind='test'), shuffle=False)