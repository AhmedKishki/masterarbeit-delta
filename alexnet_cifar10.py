from Models.alexnet import AlexNet
from Skeleton.dataloaders import CIFAR10Loaders, CIFAR10TestLoader
from Skeleton.trainloop import train_with_kfold
from Skeleton.evaluate import evaluate

train_with_kfold(AlexNet, CIFAR10Loaders, name='alexnet', num_classes=10, batch_size=128)
evaluate(AlexNet, 'alexnet_best.pt', 'CIFAR10', 'AlexNet', 'base', CIFAR10TestLoader(), num_classes=10)