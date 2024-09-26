from Models.resnet import ResNet50
from Skeleton.dataloaders import CIFAR10Loaders, CIFAR10TestLoader
from Skeleton.trainloop import train_with_kfold
from Skeleton.evaluate import evaluate

train_with_kfold(ResNet50, CIFAR10Loaders(resize=32, batch_size=128), name='resnet50', num_classes=10)
evaluate(ResNet50, 'resnet50_best.pt', 'CIFAR10', 'ResNet50', 'base', CIFAR10TestLoader(resize=32), num_classes=10)