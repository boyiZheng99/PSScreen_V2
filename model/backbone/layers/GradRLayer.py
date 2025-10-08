import torch
from torch.autograd import Function
import torch.nn as nn


class GradientReverseFunction(Function):

    @staticmethod
    def forward(ctx, input, coeff = 1.0, if_sign=False): #梯度是否sign
        ctx.coeff = coeff
        output = input * 1.0
        ctx.if_sign = if_sign
        return output

    @staticmethod
    def backward(ctx, grad_output):
        if not ctx.if_sign:
            return grad_output.neg() * ctx.coeff, None, None
        else:
            return grad_output.neg().sign() * ctx.coeff, None, None

class GradientReverseLayer(nn.Module):
    def __init__(self):
        super(GradientReverseLayer, self).__init__()

    def forward(self, *input):
        return GradientReverseFunction.apply(*input)


class weighted_GradientReverseFunction(Function):
    @staticmethod
    def forward(ctx, input, epsilon=1.0, if_sign=True):
        ctx.save_for_backward(input)
        ctx.epsilon = epsilon
        ctx.if_sign = if_sign
        return input.clone()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad = grad_output

        C = grad.size(1)
        # L2 norm along channel dim
        l2_norm = torch.norm(grad, p=2, dim=1, keepdim=True)  
        scale = ctx.epsilon * (C ** 0.5) * l2_norm

        if ctx.if_sign:
            grad = torch.sign(grad) * scale
        else:
            grad = grad * scale

        return grad.neg(), None, None  # Only first input gets grad

class weighted_GradientReverseLayer(nn.Module):
    def __init__(self):
        super().__init__()
        # self.epsilon = epsilon
        # self.if_sign = if_sign

    def forward(self, *input):
        return weighted_GradientReverseFunction.apply(*input)
