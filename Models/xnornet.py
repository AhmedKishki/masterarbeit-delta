import torch
import torch.nn as nn
import torch.nn.functional as F

class BinActiveZ(nn.Module):
    def __init__(self):
        super(BinActiveZ, self).__init__()

    def forward(self, input):
        # Binarization: -1 for negative values, 1 for positive values
        self.output = input.sign()  # sign() returns -1 for < 0, 1 for > 0, and 0 for = 0
        return self.output

    def backward(self, input, grad_output):
        # Gradient modification: set gradients to 0 for inputs < -1 and > 1
        self.grad_input = grad_output.clone()  # Clone the gradient output
        self.grad_input[input.ge(1)] = 0       # Set gradients to 0 for input >= 1
        self.grad_input[input.le(-1)] = 0      # Set gradients to 0 for input <= -1
        return self.grad_input


class BinConvolution(nn.Module):
    def __init__(self, n_input_plane, n_output_plane, kW, kH, dW=1, dH=1, padW=0, padH=0):
        super(BinConvolution, self).__init__()
        self.conv = nn.Conv2d(n_input_plane, n_output_plane, kernel_size=(kW, kH), stride=(dW, dH), padding=(padW, padH))
        self.bn = nn.BatchNorm2d(n_input_plane, eps=1e-4, momentum=None)
        self.activation = BinActiveZ()

    def forward(self, x):
        x = self.bn(x)
        x = self.activation(x)
        x = self.conv(x)
        return x


class BinMaxConvolution(nn.Module):
    def __init__(self, n_input_plane, n_output_plane, kW, kH, dW=1, dH=1, padW=0, padH=0):
        super(BinMaxConvolution, self).__init__()
        self.bin_conv = BinConvolution(n_input_plane, n_output_plane, kW, kH, dW, dH, padW, padH)
        self.pool = nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2))

    def forward(self, x):
        x = self.bin_conv(x)
        x = self.pool(x)
        return x


class Model(nn.Module):
    def __init__(self, num_classes):
        super(Model, self).__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=(11, 11), stride=(4, 4), padding=(2, 2)),
            nn.BatchNorm2d(96, eps=1e-5, momentum=None),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(3, 3), stride=(2, 2)),

            BinMaxConvolution(96, 256, 5, 5, dW=1, dH=1, padW=2, padH=2),
            BinConvolution(256, 384, 3, 3, padW=1, padH=1),
            BinConvolution(384, 384, 3, 3, padW=1, padH=1),
            BinMaxConvolution(384, 256, 3, 3, padW=1, padH=1),
            BinConvolution(256, 4096, 6, 6),
            BinConvolution(4096, 4096, 1, 1),
            nn.BatchNorm2d(4096, eps=1e-3, momentum=None),
            nn.ReLU(inplace=True),
            nn.Conv2d(4096, num_classes, kernel_size=(1, 1)),
            nn.Flatten(),
        )

    def forward(self, x):
        return self.features(x)


def XNorNet(num_classes):
    return Model(num_classes)
