from Models.resnet import ResNet18 as model
from Skeleton.dataloaders import CIFAR10Loaders, CIFAR10TestLoader
from Skeleton.trainloop import train_with_kfold
from Skeleton.evaluate import evaluate

resize = 224
batch_size = 128
dataset = 'CIFAR10'
num_classes = 10
name = 'resnet18'
model_name = 'ResNet18'
technique = 'base'

train_with_kfold(model, CIFAR10Loaders(resize=resize, batch_size=batch_size), model_save_name=name, num_classes=num_classes)
evaluate(model, f'{name}_best.pt', dataset, model_name, technique, CIFAR10TestLoader(resize=resize, batch_size=batch_size), num_classes=num_classes)