import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter

from dataloader import get_dataloaders

train_loader, valid_loader, test_loader = get_dataloaders()

class BigModel(nn.Module):
    def __init__(self):
        super(BigModel, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(8, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 32),
            nn.ReLU(),

            nn.Linear(32, 16),
            nn.ReLU(),

            nn.Linear(16, 2)  # Output layer
        )

    def forward(self, x):
        return self.network(x)

def train():
    # Initialize device, model, criterion, optimizer
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BigModel().to(device)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-3)  # Start with a larger learning rate

    # Initialize Cosine Annealing scheduler
    epochs = 1000  # Total number of epochs
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs)

    # Initialize TensorBoard writer
    writer = SummaryWriter(log_dir='runs/complex_experiment')

    # Early stopping parameters
    early_stopping_patience = 20
    no_improvement_epochs = 0

    best_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            output = model(data)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Update the learning rate scheduler
        scheduler.step()

        # Validation
        model.eval()
        valid_loss = 0
        with torch.no_grad():
            for data, target in valid_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                loss = criterion(output, target)
                valid_loss += loss.item()
        valid_loss /= len(valid_loader)

        # Log to TensorBoard
        writer.add_scalar('Loss/train', loss.item(), epoch)
        writer.add_scalar('Loss/valid', valid_loss, epoch)
        writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)

        if valid_loss < best_loss:
            print('New best model')
            print(f'Epoch {epoch+1}/{epochs}, Training Loss: {loss.item():.4f}, Validation Loss: {valid_loss:.4f}')
            best_loss = valid_loss
            torch.save(model.state_dict(), 'model_state_dict.pt')
            no_improvement_epochs = 0
        else:
            no_improvement_epochs += 1

        if no_improvement_epochs >= early_stopping_patience:
            print(f'Early stopping triggered after {epoch+1} epochs.')
            break

    # Close TensorBoard writer
    writer.close()


def evaluate(model, test_loader, y_std=47.610889, y_mean=0.0, device='cpu'):
    import numpy as np
    from sklearn.metrics import mean_squared_error

    model.to(device)
    model.eval()
    
    y_true = []
    y_pred = []
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            y_true.append(target.cpu().numpy())
            y_pred.append(output.cpu().numpy())
    
    y_true = np.concatenate(y_true, axis=0)
    y_pred = np.concatenate(y_pred, axis=0)

    # Denormalize predictions and targets
    y_true = y_true * y_std + y_mean
    y_pred = y_pred * y_std + y_mean

    mse = mean_squared_error(y_true, y_pred)
    return mse, y_true, y_pred