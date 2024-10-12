from typing import Iterator, Tuple
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

def StratifiedKFoldDataloader(
    train_dataset: Dataset,
    nfolds: int = 5,
    batch_size: int = 32,
    num_workers: int = 16,
    seed: int = 42,
) -> Iterator[Tuple[DataLoader, DataLoader]]:
    """
    Create stratified K-Fold dataloaders for training and validation.

    Parameters:
    - train_dataset (Dataset): Dataset for training.
    - test_dataset (Dataset): Dataset for testing.
    - k (int): Number of folds for K-Fold cross-validation.
    - batch_size (int): Batch size for DataLoader.
    - num_workers (int): Number of worker threads for DataLoader.
    - seed (int): Seed for random number generation.

    Yields:
    - train_loader (DataLoader): DataLoader for training data for the current fold.
    - valid_loader (DataLoader): DataLoader for validation data for the current fold.
    - test_loader (DataLoader): DataLoader for test data.
    """
    skf = StratifiedKFold(n_splits=nfolds, shuffle=True, random_state=seed)
    X = train_dataset.labels.iloc[:, 0].values
    y = train_dataset.labels.iloc[:, 1].values

    for train_idx, valid_idx in skf.split(X, y):
        train_subset = Subset(train_dataset, train_idx)
        valid_subset = Subset(train_dataset, valid_idx)
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        valid_loader = DataLoader(valid_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
        yield train_loader, valid_loader

def CIFAR10_kfoldloader(resize, nfold=5, batch_size=32, seed=42):
    from Main.datasets import CIFAR10
    return StratifiedKFoldDataloader(CIFAR10(kind='train', resize=resize), nfold, batch_size, seed)

def CIFAR10_testloader(resize, batch_size=32):
    from Main.datasets import CIFAR10
    return DataLoader(CIFAR10(kind='test', resize=resize), batch_size=batch_size, shuffle=False)

def CIFAR100_kfoldloader(resize, nfold=5, batch_size=32, seed=42):
    from Main.datasets import CIFAR100

if __name__ == '__main__':
    pass