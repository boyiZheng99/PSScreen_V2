
import torch
import torch.nn as nn
import numpy as np


class LF_Dropout(nn.Module):
    def __init__(self, ratio=0.5, dropout_p=0.2):
        super().__init__()
        self.ratio = ratio            
        self.dropout_p = dropout_p    

    def forward(self, x):
        b, c, h, w = x.shape

        fft_x = torch.fft.fft2(x)
        amp = torch.abs(fft_x)
        phase = torch.angle(fft_x)

        amp = torch.fft.fftshift(amp)


        h_crop = int(h * np.sqrt(self.ratio))
        w_crop = int(w * np.sqrt(self.ratio))  # 注意 rfft2 宽度变化
        h_start = h // 2 - h_crop // 2
        w_start = w // 2 - w_crop // 2


        low_freq_block = amp[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop]

        mask_shape = low_freq_block.shape  
        drop_mask = (torch.rand(mask_shape, device=x.device) > self.dropout_p).float()

    
        low_freq_block = low_freq_block * drop_mask
        amp[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop] = low_freq_block

        amp = torch.fft.ifftshift(amp)
        fft_new = amp * torch.exp(1j * phase)
        x_out = torch.fft.ifft2(fft_new)
        x_out = x_out.real

        return x_out


