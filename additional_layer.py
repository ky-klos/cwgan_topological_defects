import torch
import torch.nn as nn

class PrintLayer(nn.Module):
    def __init__(self, inner_most = False, unchanged = False, change = False, outer_most=False):
        super(PrintLayer, self).__init__()

        self.inner_most = inner_most
        self.outer_most = outer_most
        self.unchanged = unchanged

    def forward(self, x):
        # Do your print / debug stuff here
        if self.inner_most:
            print('inner_most')
        elif self.outer_most:
            print('outermost')
        elif self.unchanged:
            print('unchanged')
        else:
            print('change')
        print(x.shape)
        return x


    


class ComplexLinear(nn.Module):
    def __init__(self, in_features:int, out_features:int, bias:bool=True, contiguous:bool=True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.contiguous = contiguous
        self.weight = nn.Parameter(torch.complex(torch.Tensor(out_features, in_features),
                                                 torch.Tensor(out_features, in_features)))
        if bias:
            self.bias = nn.Parameter(torch.complex(torch.Tensor(out_features),
                                                   torch.Tensor(out_features)))
        else:
            self.register_parameter('bias', None)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_normal_(self.weight)
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def forward(self, x):
        return _apply_linear_complex(F.linear, x, self.weight, self.bias, self.contiguous)

def _apply_linear_complex(linear_fn, x, weight, bias, contiguous=True):
    x_r, x_i = x.real, x.imag
    w_r, w_i = weight.real, weight.imag
    b_r, b_i = (None, None) if bias is None else (bias.real, bias.imag)
    y_rr = linear_fn(x_r, w_r, b_r)
    y_ir = linear_fn(x_i, w_r, b_r)
    y_ri = linear_fn(x_r, w_i, b_i)
    y_ii = linear_fn(x_i, w_i, b_i)
    return torch.complex(y_rr-y_ii, y_ir+y_ri)


class Fourier_trafo(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(Fourier_trafo, self).__init__()
        
        self.linear = nn.Linear(in_features=in_channels, out_features = out_channels)
        self.activation = nn.LeakyReLU(negative_slope=0.01,inplace=True)

    def forward(self, x):
        #print(x.type())
        
        #print(x.shape)
        
        
        x = self.linear(x)
        #print(x.shape)
        #print(x.shape)
        x = self.activation(x)
        #print(x.shape)
        return x
