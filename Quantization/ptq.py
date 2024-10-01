import torch
import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub

class ModelQuantizer(nn.Module):
    """
    post training quantization
    """
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.qconfig = torch.ao.quantization.get_default_qconfig('fbgemm')
        self.model.qconfig = self.qconfig
        torch.ao.quantization.prepare(self.model, inplace=True)
    
    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        return self.dequant(x)

    def load_pretrained(self, state_dict_path):
        self.load_state_dict(torch.load(state_dict_path, weights_only=True))

    def quantize(self, calibration_loader):
        torch.ao.quantization.convert(self.model, inplace=True)

    def save_quantised(self, save_path):
        torch.save(self.state_dict(), f'{save_path}_quantized.pt')


if __name__ == "__main__":
    from Models.alexnet import AlexNet
    model = AlexNet(num_classes=10)
    model.load_state_dict(torch.load('/home/ida01/ew2218/delta/alexnet_1.pt', weights_only=True))
    print(model)
    model_q = ModelQuantizer(model)
    model_q.quantize()
    print(model_q)