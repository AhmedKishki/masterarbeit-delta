from Models.alexnet import AlexNet
from Skeleton.dataloaders import CIFAR10Loaders, CIFAR10TestLoader
from Skeleton.trainloop import train_with_kfold
from Skeleton.evaluate import evaluate

train_with_kfold(AlexNet, CIFAR10Loaders(resize=227, batch_size=128), name='alexnet', num_classes=10)
evaluate(AlexNet, 'alexnet_best.pt', 'CIFAR10', 'AlexNet', 'base', CIFAR10TestLoader(resize=227), num_classes=10)