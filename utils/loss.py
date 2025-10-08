import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class Partial_BCELoss(nn.Module):  #Partial BCELoss for known label supervision and pseudo label supervision

    def __init__(self, margin=0.0, reduce=None, size_average=None):
        super(Partial_BCELoss, self).__init__()
        self.margin = margin
        self.size_average = size_average
        self.reduce = reduce
        self.BCEWithLogitsLoss = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, input, target):
        input, target = input.float(), target.float()

        # Masks for positive and negative samples for each class
        positive_mask = (target > self.margin).float()  # Shape: (batch_size, num_classes)
        negative_mask = (target < -self.margin).float()  # Shape: (batch_size, num_classes)

        # Calculate individual losses for positive and negative samples
        positive_loss = self.BCEWithLogitsLoss(input, target)
        negative_loss = self.BCEWithLogitsLoss(-input, -target)

        # Calculate per-class weights based on the number of positive and negative samples
        positive_count = torch.sum(positive_mask, dim=0)  # Sum across batch for each class
        negative_count = torch.sum(negative_mask, dim=0)  # Sum across batch for each class
        total_count = positive_count + negative_count  # Total samples per class

        # Avoid division by zero by adding a small epsilon
        epsilon = 1e-8
        positive_weight = negative_count / (total_count + epsilon)  # Shape: (num_classes,)
        negative_weight = positive_count / (total_count + epsilon)  # Shape: (num_classes,)

        pos_weight_mask = torch.ones_like(positive_weight)
        neg_weight_mask = torch.ones_like(negative_weight)

        pos_weight_mask[0] = positive_weight[0]
        neg_weight_mask[0] = negative_weight[0]  

        # Apply weights to the losses
        weighted_positive_loss = pos_weight_mask * positive_mask * positive_loss
        weighted_negative_loss = neg_weight_mask * negative_mask * negative_loss

        # Combine weighted losses
        loss = weighted_positive_loss + weighted_negative_loss  # Shape: (batch_size, num_classes)

        # Reduction (if specified)
        if self.reduce:
            if self.size_average:
                # Take mean loss across all active samples (where positive or negative mask > 0)
                active_samples = (positive_mask + negative_mask) > 0
                return torch.mean(loss[active_samples]) if torch.sum(active_samples) > 0 else torch.mean(loss)
            else:
                # Take sum loss across all active samples
                active_samples = (positive_mask + negative_mask) > 0
                return torch.sum(loss[active_samples]) if torch.sum(active_samples) > 0 else torch.sum(loss)

        return loss


class Partial_KLDivergenceLoss(nn.Module): #Partial KL loss for predictions of known classes alignment
  
    def __init__(self, reduction='mean', eps=1e-10):
        super(Partial_KLDivergenceLoss, self).__init__()
        self.reduction = reduction
        self.eps = eps

    def forward(self, pred_logits, target_logits, known_label):
        """
        Args:
            pred_logits (Tensor): shape is (batch_size, num_labels)
            target_logits (Tensor): shape is (batch_size, num_labels)
            known_label (Tensor): indicate known classes, shape is (batch_size, num_labels)
        
        Returns:
            kl_loss (Tensor)
        """

        pred_probs = torch.sigmoid(pred_logits)
        target_probs = torch.sigmoid(target_logits)

        mask = (known_label!=0).float()  #mask to filter known classes

        # Compute KL loss
        kl_loss = mask * (target_probs * (torch.log(target_probs + self.eps) - torch.log(pred_probs + self.eps)) +
                          (1 - target_probs) * (torch.log(1 - target_probs + self.eps) - torch.log(1 - pred_probs + self.eps)))

        if self.reduction == 'mean':
            kl_loss = kl_loss.sum() / (mask.sum()+1e-8)
        elif self.reduction == 'sum':
            kl_loss = kl_loss.sum()
        elif self.reduction == 'none':
            pass  
        return kl_loss

class MMDLoss(nn.Module):   #MMD Loss for disease-aware vectors alignment
    '''
    Args:
    source: source domain data 
    target: target domain data 
    kernel_mul: scaling factor for the kernel function
    kernel_num: number of different Gaussian kernels used
    fix_sigma: fixed sigma values for the Gaussian kernels
    Return:
    loss: MMD loss
    '''
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5, fix_sigma=None, **kwargs):
        super(MMDLoss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = fix_sigma
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul, kernel_num, fix_sigma):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0 - total1) ** 2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul ** i)
                          for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd2(self, f_of_X, f_of_Y):
        delta = f_of_X.float().mean(0) - f_of_Y.float().mean(0)
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target):
        B, C, D = source.shape
        mmd_loss_list = []
        
        for c in range(C):  # Compute the MMD loss class by class.
            source_c = source[:, c, :]  
            target_c = target[:, c, :]  
            
            if self.kernel_type == 'linear':
                mmd_loss_c = self.linear_mmd2(source_c, target_c)
            elif self.kernel_type == 'rbf':
                batch_size = int(source_c.size()[0])
                kernels = self.guassian_kernel(
                    source_c, target_c, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
                XX = torch.mean(kernels[:batch_size, :batch_size])
                YY = torch.mean(kernels[batch_size:, batch_size:])
                XY = torch.mean(kernels[:batch_size, batch_size:])
                YX = torch.mean(kernels[batch_size:, :batch_size])
                mmd_loss_c = torch.mean(XX + YY - XY - YX)
            
            mmd_loss_list.append(mmd_loss_c)
        
        # Average MMD losses on all classes.
        total_loss = torch.mean(torch.stack(mmd_loss_list))
        return total_loss



