import torch.nn as nn
from torch.ao.quantization import QuantStub, DeQuantStub, get_default_qconfig, convert, prepare

class PTQuantizer(nn.Module):
    def __init__(self, model_instance:nn.Module, backend='fbgemm'):
        super().__init__()
        self.model = model_instance
        self.quant = QuantStub()
        self.dequant = DeQuantStub()
        self.qconfig = get_default_qconfig(backend)
        self.model.qconfig = self.qconfig
    
    def forward(self, x):
        x = self.quant(x)
        x = self.model(x)
        x = self.dequant(x)
        return x
    
    def prepare(self):
        prepare(self.model, inplace=True)
        prepare(self, inplace=True)
        
    def convert(self):
        convert(self.model, inplace=True)
        convert(self, inplace=True)