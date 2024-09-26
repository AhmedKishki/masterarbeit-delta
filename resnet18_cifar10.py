from Models.resnet import ResNet18
from Skeleton.dataloaders import CIFAR10Loaders, CIFAR10TestLoader
from Skeleton.trainloop import train_with_kfold
from Skeleton.evaluate import evaluate

train_with_kfold(ResNet18, CIFAR10Loaders(resize=32, batch_size=128), name='resnet18', num_classes=10)
evaluate(ResNet18, 'resnet18_best.pt', 'CIFAR10', 'ResNet18', 'base', CIFAR10TestLoader(resize=32), num_classes=10)