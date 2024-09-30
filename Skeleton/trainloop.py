import os
import time
import numpy as np
import torch
from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_auc_score
from torch.utils.tensorboard import SummaryWriter

def validate(model, criterion, valid_loader, device):
    model.eval()
    valid_loss = 0.0
    latency = 0.0
    valid_targets = []
    valid_outputs = []
    correct_predictions = 0
    total = 0

    with torch.no_grad():
        for data, target in valid_loader:
            data, target = data.to(device), target.to(device)
            inference_start_time = time.time()
            outputs = model(data)
            inference_end_time = time.time()
            latency += inference_end_time - inference_start_time
            
            # Calculate loss
            loss = criterion(outputs, target)
            valid_loss += loss.item()
            
            # Collect targets and outputs
            valid_targets.extend(target.cpu().numpy())
            valid_outputs.extend(torch.softmax(outputs, dim=1).cpu().numpy())  # Collect probabilities for all classes
            
            # Calculate correct predictions
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == target).sum().item()
            total += target.size(0)
    
    # Convert valid_targets to a numpy array for shape checking
    valid_targets = np.array(valid_targets)
    
    num_classes = len(np.unique(valid_targets))
    
    # Check if valid_targets is one-hot encoded or not
    if len(valid_targets.shape) == 1 or valid_targets.max() < num_classes:  # If it's not already one-hot
        valid_targets_one_hot = label_binarize(valid_targets, classes=np.arange(num_classes))
    else:
        valid_targets_one_hot = valid_targets  # If already one-hot encoded

    valid_loss /= len(valid_loader)
    
    # For multi-class AUC, use 'ovr' (one-vs-rest) or 'ovo' (one-vs-one) based on your preference
    auc = roc_auc_score(valid_targets_one_hot, valid_outputs, multi_class='ovr')
    
    accuracy = correct_predictions / total
    average_latency = latency / len(valid_loader)  # Average latency per batch

    return valid_loss, auc, accuracy, average_latency

def train_with_kfold(model, Loaders, model_save_name, k=5, epochs=100, learning_rate=0.001, **kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device=='cpu':
        print('warning using cpu!')

    criterion = torch.nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    scheduler_class = torch.optim.lr_scheduler.CosineAnnealingLR

    best_auc = 0  # Track the best AUC across all folds
    best_model_state = None  # To store the state of the best model

    # Initialize the dataset
    for fold, (train_loader, valid_loader, test_loader) in enumerate(Loaders):
        print(f'Fold {fold+1}/{k}')
        
        # Initialize the model for each fold
        model_instance = model(**kwargs).to(device)
        optimizer = optimizer_class(model_instance.parameters(), lr=learning_rate)
        scheduler = scheduler_class(optimizer, T_max=epochs//5, eta_min=1e-9)

        # Initialize TensorBoard writer
        writer = SummaryWriter(log_dir=f'runs/{model_save_name}_{fold+1}')

        # Early stopping parameters
        early_stopping_patience = epochs//5
        no_improvement_epochs = 0
        best_loss = float('inf')

        for epoch in range(epochs):
            model_instance.train()
            train_loss = 0

            # Training loop
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model_instance(data)
                loss = criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_instance.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
            train_loss /= len(train_loader)

            # Update the learning rate scheduler
            scheduler.step()

            # Validation
            valid_loss, valid_auc, valid_accuracy, valid_latency = validate(model_instance, criterion, valid_loader, device)

            # Log to TensorBoard
            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/valid', valid_loss, epoch)
            writer.add_scalar('AUC/valid', valid_auc, epoch)
            writer.add_scalar('Accuracy/valid', valid_accuracy, epoch)
            writer.add_scalar('Avg Inference Time/valid', valid_latency, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)

            # Save the model if validation loss improves
            if valid_loss <= best_loss:
                print('New best model for this fold based on loss')
                best_loss = valid_loss
                torch.save(model_instance.state_dict(), f'{model_save_name}_{fold+1}.pt')
                no_improvement_epochs = 0
            else:
                no_improvement_epochs += 1
            
            # Log
            print(f'Epoch {epoch+1}/{epochs}, lr: {optimizer.param_groups[0]["lr"]:.2e} Training Loss: {train_loss:.4f}, Validation Loss: {valid_loss:.4f}, AUC: {valid_auc:.4f}, Avg Inference Time: {valid_latency:.6f} seconds per image')

            # Early stopping
            if no_improvement_epochs >= early_stopping_patience:
                print(f'Early stopping triggered after {epoch+1} epochs for fold {fold+1}.')
                break

        # Close TensorBoard writer for this fold
        writer.close()

        # Evaluate on the test set after this fold
        model_instance.load_state_dict(torch.load(f'{model_save_name}_{fold+1}.pt'))
        test_loss, test_auc, _, _ = validate(model_instance, criterion, test_loader, device)
        print(f'Fold {fold+1}/{k}, Test Loss: {test_loss:.4f}, Test AUC: {test_auc:.4f}')

        # Track the best model across all folds
        if test_auc > best_auc:
            best_auc = test_auc
            best_model_state = model_instance.state_dict()
            print(f'New best model across all folds with Test AUC: {test_auc:.4f}')

    # After all folds, save the best model across all folds
    torch.save(best_model_state, f'{model_save_name}_best.pt')
    print(f'Best AUC across all folds: {best_auc:.4f}')

    for fold in range(k):
        model_path = f'{model_save_name}_{fold+1}.pt'
        if os.path.exists(model_path):
            os.remove(model_path)
            print(f'Deleted intermediate model file: {model_path}')