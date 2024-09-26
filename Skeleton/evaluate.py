import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import label_binarize
import time
import pandas as pd
import os

def evaluate(model, state_dict, dataset_name, name, technique, test_loader, **kwargs):
    device = 'cpu'
    criterion = torch.nn.CrossEntropyLoss()

    model = model(**kwargs).to(device)

    # Ensure the state_dict is on CPU before loading it into the model
    state_dict = {k: v.cpu() for k, v in state_dict.items()}
    model.load_state_dict(state_dict)

    # Calculate the number of parameters in the model
    num_parameters = sum(p.numel() for p in model.parameters())

    model.eval()
    test_loss = 0.0
    test_targets = []
    test_outputs = []
    
    total_inference_time = 0.0
    num_batches = 0

    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            start_time = time.time()
            outputs = model(data)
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
        'Accuracy': accuracy_score(test_targets, np.argmax(test_outputs, axis=1)),
        'Precision': precision_score(test_targets, np.argmax(test_outputs, axis=1), average='weighted'),
        'Recall': recall_score(test_targets, np.argmax(test_outputs, axis=1), average='weighted'),
        'F1 Score': f1_score(test_targets, np.argmax(test_outputs, axis=1), average='weighted')
    }

    avg_inference_time = total_inference_time / (num_batches * test_loader.batch_size) if num_batches > 0 else 0

    # Prepare the data to write to CSV
    performance_data = {
        'Dataset': dataset_name,
        'Model': name,
        'Technique': technique,
        'Parameters': num_parameters,  # Add the number of parameters
        'AUC': metrics['AUC'],
        'Accuracy': metrics['Accuracy'],
        'Precision': metrics['Precision'],
        'Recall': metrics['Recall'],
        'F1 Score': metrics['F1 Score'],
        'Latency': avg_inference_time
    }

    # Define the CSV file path
    csv_file_path = '/home/ida01/ew2218/delta/Evaluation/performance.csv'

    # Check if the CSV file exists; if not, create it with headers
    if not os.path.isfile(csv_file_path):
        df = pd.DataFrame(columns=performance_data.keys())
        df.to_csv(csv_file_path, index=False)

    # Append the performance data to the CSV
    pd.DataFrame([performance_data]).to_csv(csv_file_path, mode='a', header=False, index=False)

    return test_loss, metrics, avg_inference_time
