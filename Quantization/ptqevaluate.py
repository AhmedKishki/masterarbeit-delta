import os
import time
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize

from .calibrate import calibrate

def ptq_evaluate(model, model_id, dataset_id, technique_id, test_loader, nfolds=5, backend='fbgemm', **kwargs):
    """
    Evaluates a quantized model on a test dataset.
    
    Parameters:
        model (callable): The model class to be evaluated.
        model_id (str): Identifier for the model.
        dataset_id (str): Identifier for the dataset.
        technique_id (str): Identifier for the technique used.
        test_loader (DataLoader): DataLoader for the test dataset.
        nfolds (int): Number of folds for cross-validation.
        **kwargs: Additional arguments for the model.
    
    Returns:
        dict: Aggregated performance metrics.
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = torch.nn.CrossEntropyLoss()

    all_metrics = {
        'AUC': [],
        'Accuracy': [],
        'Latency': []
    }
    total_params = None

    for fold in range(nfolds):
        print(f'Starting fold {fold + 1}/{nfolds}')
        print('Calibrating model...')
        model_instance = calibrate(model(**kwargs), test_loader, model_id, dataset_id, fold, backend)

        if total_params is None:
            total_params = sum(p.numel() for p in model_instance.parameters())

        model_instance.eval()
        test_loss = 0.0
        test_targets, test_outputs = [], []
        total_inference_time, num_batches = 0.0, 0

        print('Testing model...')
        with torch.no_grad():
            # for data, target in test_loader:
            #     data, target = data.to(device), target.to(device)
            #     start_time = time.time()
            #     outputs = model_instance(data)
            #     total_inference_time += (time.time() - start_time) * 1000  # Convert to milliseconds
            #     loss = criterion(outputs, target)
            #     test_loss += loss.item()
            #     test_targets.extend(target.cpu().numpy())
            #     test_outputs.extend(torch.softmax(outputs, dim=1).cpu().numpy())
            #     num_batches += 1
            dummy_input = torch.randn(1, 3, 224, 224)
            output = model_instance(dummy_input)
            print(output)
            print(output.size())

        test_loss /= len(test_loader) if test_loader else 1

        # Handle one-hot encoding for metrics
        test_targets = np.array(test_targets)
        num_classes = len(np.unique(test_targets))
        test_targets_one_hot = label_binarize(test_targets, classes=np.arange(num_classes)) if len(test_targets.shape) == 1 else test_targets

        # Calculate metrics
        metrics = {
            'AUC': roc_auc_score(test_targets_one_hot, test_outputs, multi_class='ovr'),
            'Accuracy': accuracy_score(test_targets, np.argmax(test_outputs, axis=1))
        }

        avg_inference_time = total_inference_time / (num_batches * test_loader.batch_size) if num_batches > 0 else 0
        metrics['Latency'] = avg_inference_time
        
        print(f'Metrics for fold {fold + 1}: {metrics}')

        # Collect metrics for this fold
        for key in all_metrics:
            all_metrics[key].append(metrics[key])

    # Calculate and log aggregated metrics
    aggregated_metrics = {f'{metric} (avg)': np.mean(all_metrics[metric]) for metric in all_metrics}
    performance_data = {
        'Dataset': dataset_id,
        'Technique': technique_id,
        'Parameters': total_params
    }
    performance_data.update(aggregated_metrics)

    # Save performance data to CSV
    csv_file_path = f'/home/ida01/ew2218/delta/Evaluation/{model_id}_performance.csv'
    pd.DataFrame([performance_data]).to_csv(csv_file_path, mode='a', header=not os.path.isfile(csv_file_path), index=False)

    return aggregated_metrics