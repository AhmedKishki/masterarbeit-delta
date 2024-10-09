from Models.mobilenet import MobileNetSmall as model
from Main.dataloaders import CIFAR10_train_valid_loaders, CIFAR10_test_loader
from Main.trainloop import train_with_kfold
from Main.evaluate import evaluate

nfolds = 5
resize = 224
batch_size = 128
dataset_name = 'CIFAR10'
num_classes = 10
model_name = 'MobileNetV3'
model_id = 'Small'
technique_name = 'Base'

#train_with_kfold(model, model_name, model_id, dataset_name, technique_name, CIFAR10_train_valid_loaders(resize=resize, batch_size=batch_size), nfolds, num_classes=num_classes)
evaluate(model, model_name, model_id, dataset_name, technique_name, CIFAR10_test_loader(resize, batch_size), nfolds, num_classes=num_classes)


from Models.mobilenet import MobileNetLarge as model

model_id = 'Large'

train_with_kfold(model, model_name, model_id, dataset_name, technique_name, CIFAR10_train_valid_loaders(resize=resize, batch_size=batch_size), nfolds, num_classes=num_classes)
evaluate(model, model_name, model_id, dataset_name, technique_name, CIFAR10_test_loader(resize, batch_size), nfolds, num_classes=num_classes)