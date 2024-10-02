import os
import time
import shutil  # For removing the logs directory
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
            start_time = time.time()
            outputs = model(data)
            latency += time.time() - start_time
            
            valid_loss += criterion(outputs, target).item()
            valid_targets.extend(target.cpu().numpy())
            valid_outputs.extend(torch.softmax(outputs, dim=1).cpu().numpy())
            
            _, predicted = torch.max(outputs, 1)
            correct_predictions += (predicted == target).sum().item()
            total += target.size(0)
    
    valid_targets = np.array(valid_targets)
    num_classes = len(np.unique(valid_targets))
    if len(valid_targets.shape) == 1 or valid_targets.max() < num_classes:
        valid_targets_one_hot = label_binarize(valid_targets, classes=np.arange(num_classes))
    else:
        valid_targets_one_hot = valid_targets

    auc = roc_auc_score(valid_targets_one_hot, valid_outputs, multi_class='ovr')
    accuracy = correct_predictions / total
    average_latency = latency / len(valid_loader)

    return valid_loss / len(valid_loader), auc, accuracy, average_latency

def train_with_kfold(model, model_id, dataset_id, technique_id, Loaders, nfolds=5, epochs=100, learning_rate=1e-3, **kwargs):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device == 'cpu':
        print('Warning: using CPU!')

    criterion = torch.nn.CrossEntropyLoss()
    optimizer_class = torch.optim.Adam
    scheduler_class = torch.optim.lr_scheduler.CosineAnnealingLR

    log_dir = f'Logs/{model_id}_{dataset_id}_{technique_id}'
    
    for fold, (train_loader, valid_loader) in enumerate(Loaders):
        print(f'Fold {fold + 1}/{nfolds}')
        model_instance = model(**kwargs).to(device)
        optimizer = optimizer_class(model_instance.parameters(), lr=learning_rate)
        scheduler = scheduler_class(optimizer, T_max=20, eta_min=1e-9)

        writer = SummaryWriter(log_dir=f'{log_dir}_{fold+1}')
        early_stopping_patience = 20
        no_improvement_epochs = 0
        best_loss = float('inf')

        for epoch in range(epochs):
            model_instance.train()
            train_loss = 0

            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model_instance(data)
                loss = criterion(output, target)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_instance.parameters(), max_norm=1.0)
                optimizer.step()
                train_loss += loss.item()
            
            train_loss /= len(train_loader)
            scheduler.step()

            valid_loss, valid_auc, valid_accuracy, valid_latency = validate(model_instance, criterion, valid_loader, device)

            writer.add_scalar('Loss/train', train_loss, epoch)
            writer.add_scalar('Loss/valid', valid_loss, epoch)
            writer.add_scalar('AUC/valid', valid_auc, epoch)
            writer.add_scalar('Accuracy/valid', valid_accuracy, epoch)
            writer.add_scalar('Avg Inference Time/valid', valid_latency, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)

            if valid_loss <= best_loss:
                print('New best model for this fold based on loss')
                best_loss = valid_loss
                torch.save(model_instance.state_dict(), f'{model_id}_{dataset_id}_{technique_id}_{fold+1}.pt')
                no_improvement_epochs = 0
            else:
                no_improvement_epochs += 1

            print(f'Epoch {epoch + 1}/{epochs}, lr: {optimizer.param_groups[0]["lr"]:.2e}, '
                  f'Training Loss: {train_loss:.4f}, Validation Loss: {valid_loss:.4f}, '
                  f'AUC: {valid_auc:.4f}, Avg Inference Time: {valid_latency:.6f} seconds')

            if no_improvement_epochs >= early_stopping_patience:
                print(f'Early stopping triggered after {epoch + 1} epochs for fold {fold + 1}.')
                break

        writer.close()

    # Delete the TensorBoard log directory after training is complete
    if os.path.exists(log_dir):
        shutil.rmtree(log_dir)
        print(f"Deleted log directory: {log_dir}")