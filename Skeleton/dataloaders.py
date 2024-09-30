from typing import Iterator, Tuple
from torch.utils.data import Dataset, DataLoader, Subset
from sklearn.model_selection import StratifiedKFold

def StratifiedKFoldDataloadersClassification(
    train_dataset: Dataset,
    test_dataset: Dataset,
    k: int = 5,
    batch_size: int = 32,
    num_workers: int = 16,
    seed: int = 42,
) -> Iterator[Tuple[DataLoader, DataLoader, DataLoader]]:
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
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    # Assuming train_dataset.labels is a DataFrame with two columns: filenames and labels
    X = train_dataset.labels.iloc[:, 0].values  # Filenames or features
    y = train_dataset.labels.iloc[:, 1].values  # Labels

    for train_idx, valid_idx in skf.split(X, y):
        train_subset = Subset(train_dataset, train_idx)
        valid_subset = Subset(train_dataset, valid_idx)
        
        train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
        valid_loader = DataLoader(valid_subset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

        yield train_loader, valid_loader, test_loader

def CIFAR10Loaders(resize=32, k=5, batch_size=32, seed=42):
    from Skeleton.cifar10 import CIFAR10
    return StratifiedKFoldDataloadersClassification(CIFAR10(kind='train', resize=resize), CIFAR10(kind='test', resize=resize), k, batch_size, seed)

def CIFAR10TestLoader(resize=32, batch_size=32):
    from Skeleton.cifar10 import CIFAR10
    return DataLoader(CIFAR10(kind='test', resize=resize), batch_size=batch_size, shuffle=False)

if __name__ == '__main__':
    import time
    from Skeleton.cifar10 import CIFAR10
    def profile_data_loading_time(dataset, num_workers, batch_size=128):
        start_time = time.time()
        dataloader = DataLoader(dataset, batch_size=batch_size, num_workers=num_workers)
        for _ in dataloader:
            pass  # Simulate a full epoch of data loading
        end_time = time.time()
        print(f"Data loading with {num_workers} workers took {end_time - start_time:.2f} seconds")

    # Example usage
    dataset = CIFAR10(kind='train')  # Replace with your dataset
    for workers in [8, 16, 18, 20, 22, 24, 32, 64]:
        profile_data_loading_time(dataset, workers)