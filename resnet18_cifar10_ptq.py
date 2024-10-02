from Quantization.calibrate import calibrate
from Models.resnet import ResNet18 as model
from Main.dataloaders import CIFAR10_test_loader
from Quantization.ptqevaluate import ptq_evaluate

nfolds = 5
resize = 224
batch_size = 128
dataset_id = 'CIFAR10'
num_classes = 10
model_id = 'ResNet18'
backend = 'fbgemm'
technique_id = 'PTQ'+backend

ptq_evaluate(model, model_id, dataset_id, technique_id, CIFAR10_test_loader(resize, batch_size), nfolds, backend, num_classes=num_classes)