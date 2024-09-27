from Models.vgg import VGG16
from Skeleton.dataloaders import CIFAR10Loaders, CIFAR10TestLoader
from Skeleton.trainloop import train_with_kfold
from Skeleton.evaluate import evaluate

train_with_kfold(VGG16, CIFAR10Loaders(resize=227, batch_size=128), name='vgg16', num_classes=10)
evaluate(VGG16, 'vgg16_best.pt', 'CIFAR10', 'VGG16', 'base', CIFAR10TestLoader(resize=227), num_classes=10)