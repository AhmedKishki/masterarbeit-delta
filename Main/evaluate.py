import os
import time
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import label_binarize

def evaluate(model, model_id, dataset_id, technique_id, test_loader, nfolds=5, **kwargs):
    device = 'cpu'
    criterion = torch.nn.CrossEntropyLoss()

    all_metrics = {
        'AUC': [],
        'Accuracy': [],
        'Latency': []
    }
    total_params = None  # Initialize to store the number of parameters

    for fold in range(nfolds):
        model_instance = model(**kwargs).to(device)

        if nfolds > 1:
            state_dict_pt = torch.load(f"{model_id}_{dataset_id}_{technique_id}_{fold+1}.pt", weights_only=True, map_location=device)
        else:
            state_dict_pt = torch.load(f"{model_id}_{dataset_id}_{technique_id}.pt", weights_only=True, map_location=device)
        
        model_instance.load_state_dict(state_dict_pt)

        # Calculate the number of parameters only once (assuming it's the same for all folds)
        if total_params is None:
            total_params = sum(p.numel() for p in model_instance.parameters())

        model_instance.eval()
        test_loss = 0.0
        test_targets = []
        test_outputs = []
        
        total_inference_time = 0.0
        num_batches = 0

        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                start_time = time.time()
                outputs = model_instance(data)
                total_inference_time += (time.time() - start_time) * 1000  # Convert to milliseconds
                loss = criterion(outputs, target)
                test_loss += loss.item()
                test_targets.extend(target.cpu().numpy())
                test_outputs.extend(torch.softmax(outputs, dim=1).cpu().numpy())  # Get probabilities for all classes
                num_batches += 1

        test_loss /= len(test_loader) if len(test_loader) > 0 else 1  # Avoid division by zero

        # Convert test_targets to one-hot encoding if necessary
        test_targets = np.array(test_targets)
        num_classes = len(np.unique(test_targets))
        if len(test_targets.shape) == 1 or test_targets.max() < num_classes:  # If not already one-hot
            test_targets_one_hot = label_binarize(test_targets, classes=np.arange(num_classes))
        else:
            test_targets_one_hot = test_targets  # If already one-hot encoded

        # Calculate metrics for multiclass classification
        test_outputs = np.array(test_outputs)

        metrics = {
            'AUC': roc_auc_score(test_targets_one_hot, test_outputs, multi_class='ovr'),
            'Accuracy': accuracy_score(test_targets, np.argmax(test_outputs, axis=1))
        }

        avg_inference_time = total_inference_time / (num_batches * test_loader.batch_size) if num_batches > 0 else 0
        metrics['Latency'] = avg_inference_time

        # Collect metrics for this fold
        for key in all_metrics:
            all_metrics[key].append(metrics[key])

    # Calculate average and standard deviation for each metric
    aggregated_metrics = {
        f'{metric} (avg)': np.mean(all_metrics[metric]) for metric in all_metrics
    }
    std_metrics = {
        f'{metric} (std)': np.std(all_metrics[metric]) for metric in ['AUC', 'Accuracy']
    }

    # Combine avg and std metrics with Accuracy first and format in scientific notation
    aggregated_metrics = {
        'Accuracy(avg)': f"{np.mean(all_metrics['Accuracy']):.3f}",
        'Accuracy(std)': f"{np.std(all_metrics['Accuracy']):.3f}",
        'AUC(avg)': f"{np.mean(all_metrics['AUC']):.3f}",
        'AUC(std)': f"{np.std(all_metrics['AUC']):.3f}",
        'Latency(ms)': f"{np.mean(all_metrics['Latency']):.3f}"
    }

    # Add additional information
    performance_data = {
        'Dataset': dataset_id,
        'Technique': technique_id,
        'Parameters': total_params
    }
    performance_data.update(aggregated_metrics)

    # Define the CSV file path
    csv_file_path = f'/home/ida01/ew2218/delta/Evaluation/{model_id}_performance.csv'

    if not os.path.isfile(csv_file_path):
        df = pd.DataFrame(columns=performance_data.keys())
        df.to_csv(csv_file_path, index=False)

    # Append the aggregated performance data to the CSV
    pd.DataFrame([performance_data]).to_csv(csv_file_path, mode='a', header=False, index=False)

    return aggregated_metrics
