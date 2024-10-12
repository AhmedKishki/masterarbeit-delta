from Models.xnornet import XNorNet as model
from Main.dataloaders import CIFAR10_kfoldloader, CIFAR10_testloader
from Main.trainloop import train_with_kfold
from Main.evaluate import evaluate

nfolds = 5
resize = 224
batch_size = 128
dataset_name = 'CIFAR10'
num_classes = 10
model_name = 'AlexNet'
model_id = 'XNorNet'
technique_name = 'Base'

train_with_kfold(model, model_name, model_id, dataset_name, technique_name, CIFAR10_kfoldloader(resize=resize, batch_size=batch_size), nfolds, num_classes=num_classes)
evaluate(model, model_name, model_id, dataset_name, technique_name, CIFAR10_testloader(resize, batch_size), nfolds, num_classes=num_classes)
