from .trainloop import train_with_kfold
from .evaluate import evaluate

def run(model, trainloader, testloader, model_id, dataset_id, technique_id, nfolds=5, epochs=100, learning_rate=0.001, **kwargs):
    train_with_kfold(model, trainloader, model_id, dataset_id, nfolds, epochs, learning_rate, **kwargs)
    evaluate(model, model_id, dataset_id, technique_id, testloader, nfolds, **kwargs)