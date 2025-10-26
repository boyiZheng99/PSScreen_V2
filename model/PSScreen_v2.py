import numpy as np

import torch
import torch.nn as nn

from .backbone.Uresnet import uresnet101
from .SemanticDecoupling import SemanticDecoupling
from .Element_Wise_Layer import Element_Wise_Layer
import torch.nn.functional as F

class PSScreen_v2(nn.Module):

    def __init__(self, wordFeatures,
                 imageFeatureDim=1024, intermediaDim=512, outputDim=1024,
                 classNum=11, wordFeatureDim=300,alpha=0.95, feature_aug='DSU',mask_ratio=0.2,drop_p=0.2,
                 ):

        super(PSScreen_v2, self).__init__()

        self.backbone = uresnet101(feature_aug=feature_aug,mask_ratio=mask_ratio,drop_p=drop_p)

        if imageFeatureDim != 2048:
            self.changeChannel = nn.Sequential(nn.Conv2d(2048, imageFeatureDim, kernel_size=1, stride=1, bias=False),
                                               nn.BatchNorm2d(imageFeatureDim), )

        self.classNum = classNum

        self.outputDim = outputDim
        self.intermediaDim = intermediaDim
        self.wordFeatureDim = wordFeatureDim
        self.imageFeatureDim = imageFeatureDim

        self.wordFeatures = self.load_features(wordFeatures)  #load disease description embedding

        self.SemanticDecoupling = SemanticDecoupling(classNum, imageFeatureDim, wordFeatureDim,
                                                     intermediaDim=intermediaDim)

        self.classifiers = Element_Wise_Layer(classNum, outputDim)
        self.alpha = alpha
        self.sigmoid = nn.Sigmoid()
        self.fcSemantic = nn.Linear(imageFeatureDim, outputDim)

        self.classifier = nn.Linear(2048, classNum)


    def forward(self, input, target=None):

        F, F_tilde = self.backbone(input, False)  # original features
        y_hat, f = self.process_feature_map(F)

        if (not self.training):
            return y_hat

        y_tilde, f_tilde = self.process_feature_map(F_tilde)

        F_bar, _ = self.backbone(input)  # augmented features
        y_bar, f_bar = self.process_feature_map(F_bar)  #predictions and disease-aware vectors


        if target is None:
            return y_hat, y_bar, y_tilde, f, f_bar
        
        y_psd = self.cal_pseudolabel(target,y_hat)    #generate pseudo labels


        return y_hat, y_bar,  y_tilde, y_psd, f, f_bar
    
    

    def process_feature_map(self, feature_map):
        batchSize = feature_map.size(0)
        if feature_map.size(1) != self.imageFeatureDim:
            feature_map = self.changeChannel(feature_map)
        semantic_feature = self.SemanticDecoupling(feature_map, self.wordFeatures)[0]    #Semantic decoupling, shape is (batchSize, classNum, outputDim)
        outputSemantic = torch.tanh(self.fcSemantic(semantic_feature))                              
        result = self.classifiers(outputSemantic)   #classify
        return result, semantic_feature

    def cal_pseudolabel(self,target,result):  #generate pseudo labels based on predictions and thresholds
        pseudolabel = torch.zeros_like(target)
        mask = torch.zeros_like(target)
        mask[~((target == 1) | (target == -1))] = 1
        result_clone = result.detach() 
        result_clone = self.sigmoid(result_clone)
        pseudolabel[result_clone > self.alpha] = 1
        pseudolabel[result_clone < 1-self.alpha] = -1
        pseudolabel = pseudolabel*mask
        return pseudolabel

    def load_features(self, wordFeatures):
        return nn.Parameter(torch.from_numpy(wordFeatures.astype(np.float32)), requires_grad=False)


