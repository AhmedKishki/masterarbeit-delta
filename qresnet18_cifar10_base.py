from Models.qresnet import QResNet18 as model
from Main.dataloaders import CIFAR10_train_valid_loaders, CIFAR10_test_loader
from Main.trainloop import train_with_kfold
from Main.evaluate import evaluate

nfolds=5
resize = 224
batch_size = 128
dataset_id = 'CIFAR10'
num_classes = 10
model_id = 'ResNet18'
technique_id = 'Quantizable_fbgemm'

#train_with_kfold(model, model_id, dataset_id, technique_id, CIFAR10_train_valid_loaders(resize=resize, batch_size=batch_size), nfolds, num_classes=num_classes, quantize=False, backend="fbgemm")
evaluate(model, model_id, dataset_id, technique_id, CIFAR10_test_loader(resize, batch_size), nfolds, num_classes=num_classes, quantize=False, backend="fbgemm")