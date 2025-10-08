import torch
import torch.nn as nn
import numpy as np
from torch.nn import functional as F
import random
from torch.autograd import Function
import torch.fft
from math import sqrt
from .GradRLayer import GradientReverseLayer,weighted_GradientReverseLayer as GradientReverseLayer,weighted_GradientReverseLayer


class LayerNorm2d(nn.Module):
    def __init__(self, num_channels: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(num_channels))
        self.bias = nn.Parameter(torch.zeros(num_channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        x = self.weight[:, None, None] * x + self.bias[:, None, None]
        return x

class CSU(nn.Module):
    """
    Distribution Uncertainty Module
        Args:
        p   (float): probabilty of foward distribution uncertainty module, p in [0,1].
        dim   (int): dimension of feature map channels

    """

    def __init__(self, dim=384, p=0.5, eps=1e-6, alpha=0.3,mask_ratio=0.5):
        super(CSU, self).__init__()
        self.eps = eps
        self.p = p
        self.alpha = alpha
        self.beta = torch.distributions.Beta(alpha, alpha)
    
    def __repr__(self):
        return f'CorrelatedDistributionUncertainty with p {self.p} and alpha {self.alpha}'

    def forward(self, x,st_Ucertain):
        if (not self.training) or (np.random.random()) > self.p or st_Ucertain==False:
            return x

        B, C = x.size(0), x.size(1)
        mu = torch.mean(x, dim=[2, 3], keepdim=True)
        sig = (x.var(dim=[2, 3], keepdim=True) + self.eps).sqrt()
        # mu, sig = mu.detach(), sig.detach()
        x_normed = (x - mu) / sig

        factor = self.beta.sample((B, 1, 1, 1)).to(x.device)

        mu_squeeze = torch.squeeze(mu)
        mean_mu = torch.mean(mu_squeeze, dim=0, keepdim=True)
        correlation_mu = (mu_squeeze-mean_mu).T @ (mu_squeeze-mean_mu) / B

        sig_squeeze = torch.squeeze(sig)
        mean_sig = torch.mean(sig_squeeze, dim=0, keepdim=True)
        correlation_sig = (sig_squeeze.T-mean_sig.T) @ (sig_squeeze-mean_sig) / B

        with torch.no_grad():
            try:
                _, mu_eng_vector = torch.linalg.eigh(C*correlation_mu+self.eps*torch.eye(C, device=x.device))
                # mu_corr_matrix = mu_eng_vector @ torch.sqrt(torch.diag(torch.clip(mu_eng_value, min=1e-10))) @ (mu_eng_vector.T)
            except:
                mu_eng_vector = torch.eye(C, device=x.device)
            
            if not torch.all(torch.isfinite(mu_eng_vector)) or torch.any(torch.isnan(mu_eng_vector)):
                mu_eng_vector = torch.eye(C, device=x.device)

            try:
                _, sig_eng_vector = torch.linalg.eigh(C*correlation_sig+self.eps*torch.eye(C, device=x.device))
                # sig_corr_matrix = sig_eng_vector @ torch.sqrt(torch.diag(torch.clip(sig_eng_value, min=1e-10))) @ (sig_eng_vector.T)
            except:
                sig_eng_vector = torch.eye(C, device=x.device)

            if not torch.all(torch.isfinite(sig_eng_vector )) or torch.any(torch.isnan(sig_eng_vector)):
                sig_eng_vector = torch.eye(C, device=x.device)

        mu_corr_matrix = mu_eng_vector @ torch.diag(torch.sqrt(torch.clip(torch.diag((mu_eng_vector.T)@ correlation_mu @ mu_eng_vector),min=1e-12))) @ (mu_eng_vector.T)
        sig_corr_matrix = sig_eng_vector @ torch.diag(torch.sqrt(torch.clip(torch.diag((sig_eng_vector.T)@ correlation_sig @ sig_eng_vector), min=1e-12))) @ (sig_eng_vector.T)

        gaussian_mu = (torch.randn(B, 1, C, device=x.device) @ mu_corr_matrix)
        gaussian_mu = torch.reshape(gaussian_mu, (B, C, 1, 1))

        gaussian_sig = (torch.randn(B, 1, C, device=x.device) @ sig_corr_matrix)
        gaussian_sig = torch.reshape(gaussian_sig, (B, C, 1, 1))

        mu_mix = mu + factor*gaussian_mu
        sig_mix = sig + factor*gaussian_sig

        return x_normed * sig_mix + mu_mix


class pAdain(nn.Module):
    def __init__(self, dim=384, p=0.01, eps=1e-5, mask_ratio=0.5):
        super(pAdain, self).__init__()
        self.p = p
        self.eps = eps

    def forward(self, x, st_Ucertain):
        permute = random.random() < self.p
        if not self.training or st_Ucertain==False or permute:
            return x
        else:
            perm_indices = torch.randperm(x.size()[0])
        size = x.size()
        N, C, H, W = size
        if (H, W) == (1, 1):
            print('encountered bad dims')
            return x
        return adaptive_instance_normalization(x, x[perm_indices], self.eps)

    def extra_repr(self) -> str:
        return 'p={}'.format(
            self.p
        )


def calc_mean_std(feat, eps=1e-5):
    size = feat.size()
    assert (len(size) == 4)
    N, C, H, W = size
    feat_std = torch.sqrt(feat.view(N, C, -1).var(dim=2).view(N, C, 1, 1) + eps)
    feat_mean = feat.view(N, C, -1).mean(dim=2).view(N, C, 1, 1)
    return feat_mean, feat_std


def adaptive_instance_normalization(content_feat, style_feat, eps=1e-5):
    assert (content_feat.size()[:2] == style_feat.size()[:2])
    size = content_feat.size()
    style_mean, style_std = calc_mean_std(style_feat.detach(), eps)
    content_mean, content_std = calc_mean_std(content_feat, eps)
    content_std = content_std + eps  # to avoid division by 0
    normalized_feat = (content_feat - content_mean.expand(
        size)) / content_std.expand(size)
    return normalized_feat * style_std.expand(size) + style_mean.expand(size)


class MixStyle(nn.Module):
    """MixStyle.
    Reference:
      Zhou et al. Domain Generalization with MixStyle. ICLR 2021.
    """

    def __init__(self, dim=384, p=0.5, alpha=0.1, eps=1e-6, mix='random',mask_ratio=0.5):
        """
        Args:
          p (float): probability of using MixStyle.
          alpha (float): parameter of the Beta distribution.
          eps (float): scaling parameter to avoid numerical issues.
          mix (str): how to mix.
        """
        super().__init__()
        self.p = p
        self.beta = torch.distributions.Beta(alpha, alpha)
        self.eps = eps
        self.alpha = alpha
        self.mix = mix
        self._activated = True

    def __repr__(self):
        return f'MixStyle(p={self.p}, alpha={self.alpha}, eps={self.eps}, mix={self.mix})'

    def set_activation_status(self, status=True):
        self._activated = status

    def update_mix_method(self, mix='random'):
        self.mix = mix

    def forward(self, x, st_Ucertain):
        if not self.training or st_Ucertain==False:
            return x

        if random.random() > self.p:
            return x

        B = x.size(0)

        mu = x.mean(dim=[2, 3], keepdim=True)
        var = x.var(dim=[2, 3], keepdim=True)
        sig = (var + self.eps).sqrt()
        mu, sig = mu.detach(), sig.detach()
        x_normed = (x-mu) / sig

        lmda = self.beta.sample((B, 1, 1, 1))
        lmda = lmda.to(x.device)

        if self.mix == 'random':
            # random shuffle
            perm = torch.randperm(B)

        elif self.mix == 'crossdomain':
            # split into two halves and swap the order
            perm = torch.arange(B - 1, -1, -1) # inverse index
            perm_b, perm_a = perm.chunk(2)
            perm_b = perm_b[torch.randperm(B // 2)]
            perm_a = perm_a[torch.randperm(B // 2)]
            perm = torch.cat([perm_b, perm_a], 0)

        else:
            raise NotImplementedError

        mu2, sig2 = mu[perm], sig[perm]
        mu_mix = mu*lmda + mu2 * (1-lmda)
        sig_mix = sig*lmda + sig2 * (1-lmda)

        return x_normed*sig_mix + mu_mix


class DistributionUncertainty(nn.Module):
    """
    Distribution Uncertainty Module
        Args:
        p   (float): probabilty of foward distribution uncertainty module, p in [0,1].

    """
    def __init__(self, dim=384, p=0.5, eps=1e-6, mask_ratio=0.5):
        super(DistributionUncertainty, self).__init__()
        self.eps = eps
        self.p = p
        self.factor = 1.0

    def _reparameterize(self, mu, std):
        epsilon = torch.randn_like(std) * self.factor
        return mu + epsilon * std

    def sqrtvar(self, x):
        t = (x.var(dim=0, keepdim=True) + self.eps).sqrt()   #C
        t = t.repeat(x.shape[0], 1) #B*C
        return t

    def forward(self, x, st_Ucertain):

        if (not self.training) or (np.random.random()) > self.p or st_Ucertain==False:
            return x

        mean = x.mean(dim=[2, 3], keepdim=False) #B*C
        std = (x.var(dim=[2, 3], keepdim=False) + self.eps).sqrt() #B*C

        sqrtvar_mu = self.sqrtvar(mean)
        sqrtvar_std = self.sqrtvar(std)

        beta = self._reparameterize(mean, sqrtvar_mu)
        gamma = self._reparameterize(std, sqrtvar_std)

        x = (x - mean.reshape(x.shape[0], x.shape[1], 1, 1)) / std.reshape(x.shape[0], x.shape[1], 1, 1)
        x = x * gamma.reshape(x.shape[0], x.shape[1], 1, 1) + beta.reshape(x.shape[0], x.shape[1], 1, 1)

        return x

class ALOFT(nn.Module):

    def __init__(self,dim=384,mask_ratio=0.5, uncertainty_model=1, gauss_or_uniform=0):

        super(ALOFT, self).__init__()
        self.mask_ratio = mask_ratio
        self.uncertainty_model = uncertainty_model
        self.gauss_or_uniform = gauss_or_uniform
        self.eps = 1e-6
        self.factor = 1.0

    
    def forward(self, x, st_Ucertain):

        if st_Ucertain==False:
            return x
        
        b,c,h,w = x.shape
        x = x.permute(0,2,3,1)
        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')

        x = self.spectrum_noise(x, ratio=self.mask_ratio,
                                        uncertainty_model=self.uncertainty_model,
                                        gauss_or_uniform=self.gauss_or_uniform)

        x = torch.fft.irfft2(x, s=(h, w), dim=(1, 2), norm='ortho')

        x = x.permute(0,3,1,2)

        return x


    def _reparameterize(self, mu, std, epsilon_norm):
        # epsilon = torch.randn_like(std) * self.factor
        epsilon = epsilon_norm * self.factor
        mu_t = mu + epsilon * std
        return mu_t

    def spectrum_noise(self, img_fft, ratio=1.0, 
                       uncertainty_model=1, gauss_or_uniform=0):
        """Input image size: ndarray of [H, W, C]"""
        """noise_mode: 1 amplitude; 2: phase 3:both"""
        """uncertainty_model: 1 batch-wise modeling 2: channel-wise modeling 3:token-wise modeling"""
        if (not self.training) or (random.random() > 0.5):
            return img_fft
        batch_size, h, w, c = img_fft.shape

        img_abs, img_pha = torch.abs(img_fft), torch.angle(img_fft)

        img_abs = torch.fft.fftshift(img_abs, dim=(1))

        h_crop = int(h * sqrt(ratio))
        w_crop = int(w * sqrt(ratio))
        h_start = h // 2 - h_crop // 2
        w_start = 0

        img_abs_ = img_abs.clone()

        if uncertainty_model == 1:
            # batch level modeling
            miu = torch.mean(img_abs_[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :], dim=(1, 2),
                                keepdim=True)
            var = torch.var(img_abs_[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :], dim=(1, 2),
                            keepdim=True)
            sig = (var + self.eps).sqrt()  # Bx1x1xC

            var_of_miu = torch.var(miu, dim=0, keepdim=True)
            var_of_sig = torch.var(sig, dim=0, keepdim=True)
            sig_of_miu = (var_of_miu + self.eps).sqrt().repeat(miu.shape[0], 1, 1, 1)
            sig_of_sig = (var_of_sig + self.eps).sqrt().repeat(miu.shape[0], 1, 1, 1)  # Bx1x1xC

            if gauss_or_uniform == 0:
                epsilon_norm_miu = torch.randn_like(sig_of_miu)  # N(0,1)
                epsilon_norm_sig = torch.randn_like(sig_of_sig)

                miu_mean = miu
                sig_mean = sig

                beta = self._reparameterize(mu=miu_mean, std=sig_of_miu, epsilon_norm=epsilon_norm_miu)
                gamma = self._reparameterize(mu=sig_mean, std=sig_of_sig, epsilon_norm=epsilon_norm_sig)
            elif gauss_or_uniform == 1:
                epsilon_norm_miu = torch.rand_like(sig_of_miu) * 2 - 1.  # U(-1,1)
                epsilon_norm_sig = torch.rand_like(sig_of_sig) * 2 - 1.
                beta = self._reparameterize(mu=miu, std=sig_of_miu, epsilon_norm=epsilon_norm_miu)
                gamma = self._reparameterize(mu=sig, std=sig_of_sig, epsilon_norm=epsilon_norm_sig)
            else:
                epsilon_norm_miu = torch.randn_like(sig_of_miu)  # N(0,1)
                epsilon_norm_sig = torch.randn_like(sig_of_sig)
                beta = self._reparameterize(mu=miu, std=1., epsilon_norm=epsilon_norm_miu)
                gamma = self._reparameterize(mu=sig, std=1., epsilon_norm=epsilon_norm_sig)

            # adjust statistics for each sample
            img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :] = gamma * (
                    img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :] - miu) / sig + beta

        elif uncertainty_model == 2:
            # element level modeling
            miu_of_elem = torch.mean(img_abs_[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :], dim=0,
                                        keepdim=True)
            var_of_elem = torch.var(img_abs_[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :], dim=0,
                                    keepdim=True)
            sig_of_elem = (var_of_elem + self.eps).sqrt()  # 1xHxWxC

            if gauss_or_uniform == 0:
                epsilon_sig = torch.randn_like(
                    img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :])  # BxHxWxC N(0,1)
                gamma = epsilon_sig * sig_of_elem * self.factor
            elif gauss_or_uniform == 1:
                epsilon_sig = torch.rand_like(
                    img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :]) * 2 - 1.  # U(-1,1)
                gamma = epsilon_sig * sig_of_elem * self.factor
            else:
                epsilon_sig = torch.randn_like(
                    img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :])  # BxHxWxC N(0,1)
                gamma = epsilon_sig * self.factor

            img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :] = \
                img_abs[:, h_start:h_start + h_crop, w_start:w_start + w_crop, :] + gamma
    
        img_abs = torch.fft.ifftshift(img_abs, dim=(1))  # recover
        img_mix = img_abs * (np.e ** (1j * img_pha))
        return img_mix


class AdvStyle(nn.Module):

    def __init__(self, dim=384, p=0.5, eps=1e-6, adv_weight=1.0,mask_ratio=0.5):
        super(AdvStyle, self).__init__()
        self.eps = eps
        self.p = p
        self.factor = 1.0

        self.sqrtvar_mu  =  torch.nn.Parameter(torch.FloatTensor(1,dim,1,1), requires_grad=True)
        self.sqrtvar_std  =  torch.nn.Parameter(torch.FloatTensor(1,dim,1,1), requires_grad=True)
        self.sqrtvar_mu.data.fill_(0.1) 
        self.sqrtvar_std.data.fill_(0.1) 
        self.first_flag = True
        self.adv_weight = adv_weight
        self.grl_mean = GradientReverseLayer()  
        self.grl_std = GradientReverseLayer()


    def _reparameterize(self, mu, std):
        epsilon = torch.randn_like(std) * self.factor
        return mu + epsilon * std

    def sqrtvar(self, x):
        t = (x.var(dim=0, keepdim=True) + self.eps).sqrt()   #C
        t = t.repeat(x.shape[0], 1) #B*C
        return t


    def forward(self, x, st_Ucertain):

        if (not self.training) or (st_Ucertain==False) or (random.random()<0.5):
            return x

        mean = x.mean(dim=[2, 3], keepdim=True) #B*C
        std = (x.var(dim=[2, 3], keepdim=True) + self.eps).sqrt() #B*C

        x_normed =(x-mean) / std

        if self.first_flag:
            var_mean = mean.var(0, keepdim=True)
            var_std = std.var(0, keepdim=True)
            sig_mean = (var_mean + self.eps).sqrt()
            sig_std = (var_std + self.eps).sqrt()
            sig_mean = sig_mean.detach()
            sig_std = sig_std.detach()
            self.sqrtvar_mu.data = sig_mean
            self.sqrtvar_std.data = sig_std
            self.first_flag = False


        initial_mean_std = torch.randn(mean.size()).cuda()
        initial_std_std = torch.randn(std.size()).cuda()
        new_mu = initial_mean_std * self.grl_mean(self.sqrtvar_mu , self.adv_weight) + mean
        new_sig = initial_std_std * self.grl_std(self.sqrtvar_std, self.adv_weight) + std

        return x_normed * new_sig + new_mu


class CAIC(nn.Module):

    def __init__(self, dim=384, p=0.5, eps=1e-6, mask_ratio=0.5):
        super(CAIC, self).__init__()
        self.eps = eps
        self.p = p
        self.factor = 1.0

        self.adv_mu  =  torch.nn.Parameter(torch.FloatTensor(16,dim,1,1), requires_grad=True)
        self.adv_std  =  torch.nn.Parameter(torch.FloatTensor(16,dim,1,1), requires_grad=True)
        self.first_flag = True
        self.grl_mean = weighted_GradientReverseLayer() 
        self.grl_std = weighted_GradientReverseLayer() 
        self.epsilon_list=[0.8,0.08,0.008]


    def forward(self, x, st_Ucertain):

        if (not self.training) or (st_Ucertain==False) or (random.random()<0.5):
            return x

        mean = x.mean(dim=[2, 3], keepdim=True) #B*C*1*1
        std = (x.var(dim=[2, 3], keepdim=True) + self.eps).sqrt() #B*C*1*1

        x_normed =(x-mean) / std

        

        if self.first_flag:
            self.adv_mu.data = mean.detach()
            self.adv_std.data = std.detach()

            self.first_flag = False

        index = torch.randint(0, len(self.epsilon_list), (1, ))[0]
        epsilon = self.epsilon_list[index]


        new_mu = self.grl_mean(self.adv_mu, epsilon, True)
        new_sig = self.grl_std(self.adv_std, epsilon, True)

        if x_normed.shape!=new_mu.shape:
            new_mu = new_mu[:x_normed.size(0)]
            new_sig = new_sig[:x_normed.size(0)]

        return x_normed * new_sig + new_mu



class StyleAdv(nn.Module):

    def __init__(self, dim=384, p=0.5, eps=1e-6, mask_ratio=0.5):
        super(StyleAdv, self).__init__()
        self.eps = eps
        self.p = p
        self.factor = 1.0

        self.adv_mu  =  torch.nn.Parameter(torch.FloatTensor(16,dim,1,1), requires_grad=True)
        self.adv_std  =  torch.nn.Parameter(torch.FloatTensor(16,dim,1,1), requires_grad=True)
        self.first_flag = True
        self.grl_mean = GradientReverseLayer() 
        self.grl_std = GradientReverseLayer() 
        self.epsilon_list=[0.8,0.08,0.008]


    def forward(self, x, st_Ucertain):

        if (not self.training) or (st_Ucertain==False) or (random.random()<0.5):
            return x

        mean = x.mean(dim=[2, 3], keepdim=True) #B*C*1*1
        std = (x.var(dim=[2, 3], keepdim=True) + self.eps).sqrt() #B*C*1*1

        x_normed =(x-mean) / std

        if self.first_flag:
            self.adv_mu.data = mean.detach()
            self.adv_std.data = std.detach()

            self.first_flag = False

        index = torch.randint(0, len(self.epsilon_list), (1, ))[0]
        epsilon = self.epsilon_list[index]


        new_mu = self.grl_mean(self.adv_mu, epsilon, True)
        new_sig = self.grl_std(self.adv_std, epsilon, True)

        if x_normed.shape!=new_mu.shape:
            new_mu = new_mu[:x_normed.size(0)]
            new_sig = new_sig[:x_normed.size(0)]

        return x_normed * new_sig + new_mu



class LF_Uncert(nn.Module):
    def __init__(self,dim=384, mask_ratio=0.5):

        super(LF_Uncert, self).__init__()
        self.mask_ratio = mask_ratio
        self.eps = 1e-6
        self.factor = 1.0       
        self.sqrtvar_miu  =  torch.nn.Parameter(torch.FloatTensor(1,dim,1,1), requires_grad=True)
        self.sqrtvar_sig  =  torch.nn.Parameter(torch.FloatTensor(1,dim,1,1), requires_grad=True)
        self.sqrtvar_miu.data.fill_(0.1) 
        self.sqrtvar_sig.data.fill_(0.1) 
        self.first_flag = True
        self.grl_miu = GradientReverseLayer()  
        self.grl_sig = GradientReverseLayer()
        self.first_flag = True
        self.epsilon_list = [0.8,0.08,0.008]
  
    def forward(self, x, st_Ucertain):
        if st_Ucertain==False or (not self.training) or (random.random() > 0.5):
            return x
        
        b,c,h,w = x.shape
        x = torch.fft.fft2(x)

        x = self.spectrum_noise(x, ratio=self.mask_ratio)
        x = torch.fft.ifft2(x)
        x = x.real
        return x


    def _reparameterize(self, mu, std, epsilon_norm):
        epsilon = epsilon_norm * self.factor
        mu_t = mu + epsilon * std
        return mu_t

    def spectrum_noise(self, img_fft, ratio=1.0):
    
        batch_size, c, h, w,  = img_fft.shape

        img_abs, img_pha = torch.abs(img_fft), torch.angle(img_fft)

        img_abs = torch.fft.fftshift(img_abs)

        h_crop = int(h * sqrt(ratio))
        w_crop = int(w * sqrt(ratio))
        h_start = h // 2 - h_crop // 2
        w_start = w // 2 - w_crop// 2

        img_abs_ = img_abs.clone()

      
        # batch level modeling
        miu = torch.mean(img_abs_[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop], dim=(2, 3),  #b*c*1*1
                            keepdim=True)
        var = torch.var(img_abs_[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop], dim=(2, 3),
                        keepdim=True)
        sig = (var + self.eps).sqrt()  # Bx1x1xC

        if self.first_flag:
            var_miu = miu.var(0, keepdim=True)     #1*c*1*1
            var_sig = sig.var(0, keepdim=True)
            sig_miu = (var_miu + self.eps).sqrt()
            sig_sig = (var_sig + self.eps).sqrt()
            sig_miu = sig_miu.detach()
            sig_sig = sig_sig.detach()
            self.sqrtvar_miu.data = sig_miu  # # 1x1x1xC
            self.sqrtvar_sig.data = sig_sig
            self.first_flag = False

        index = torch.randint(0, len(self.epsilon_list), (1, ))[0]
        epsilon = self.epsilon_list[index]
        
        epsilon_norm_miu = torch.randn_like(miu)  # N(0,1)
        epsilon_norm_sig = torch.randn_like(sig)

        sig_of_miu = self.grl_miu(self.sqrtvar_miu , epsilon, True).repeat(miu.shape[0], 1, 1, 1)
        sig_of_sig = self.grl_sig(self.sqrtvar_sig , epsilon, True).repeat(sig.shape[0], 1, 1, 1)

        beta = self._reparameterize(mu=miu, std=sig_of_miu, epsilon_norm=epsilon_norm_miu)
        gamma = self._reparameterize(mu=sig, std=sig_of_sig, epsilon_norm=epsilon_norm_sig)
        
        # adjust statistics for each sample
        img_abs[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop] = gamma * (
                img_abs[:, :, h_start:h_start + h_crop, w_start:w_start + w_crop] - miu) / sig + beta


        img_abs = torch.fft.ifftshift(img_abs)  # recover
        img_mix = img_abs * (np.e ** (1j * img_pha))
        return img_mix

