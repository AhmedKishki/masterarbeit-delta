import torch
from .ptquantizer import PTQuantizer

def calibrate(model_instance, calibrationloader, model_id, dataset_id, fold, backend='fbgemm'):
    model_instance.load_state_dict(torch.load(f'{model_id}_{dataset_id}_Base_{fold+1}.pt', map_location='cpu', weights_only=True))
    model_q = PTQuantizer(model_instance, backend)
    model_q.prepare()
    
    model_q.eval()
    with torch.no_grad():
        for i, (data, _) in enumerate(calibrationloader):
            if i > 4:
                break
            model_q(data)
    
    model_q.convert()
    return model_q