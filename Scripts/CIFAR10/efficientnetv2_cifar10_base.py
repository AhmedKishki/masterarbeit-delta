from Models.efficientnet import EfficientNetV2_S as model
from Main.dataloaders import CIFAR10_kfoldloader, CIFAR10_testloader
from Main.trainloop import train_with_kfold
from Main.evaluate import evaluate

nfolds = 5
resize = 224
batch_size = 128
dataset_name = 'CIFAR10'
num_classes = 10
model_name = 'EfficientNetV2'
model_id = 'S'
technique_name = 'Base'

train_with_kfold(model, model_name, model_id, dataset_name, technique_name, CIFAR10_kfoldloader(resize=resize, batch_size=batch_size), nfolds, num_classes=num_classes)
evaluate(model, model_name, model_id, dataset_name, technique_name, CIFAR10_testloader(resize, batch_size), nfolds, num_classes=num_classes)

from Models.efficientnet import EfficientNetV2_M as model
model_id = 'M'

train_with_kfold(model, model_name, model_id, dataset_name, technique_name, CIFAR10_kfoldloader(resize=resize, batch_size=batch_size), nfolds, num_classes=num_classes)
evaluate(model, model_name, model_id, dataset_name, technique_name, CIFAR10_testloader(resize, batch_size), nfolds, num_classes=num_classes)