#!/bin/bash

#2 V100 GPUs

dataset='retinal_disease'
post='test'
printFreq=100

resumeModel='./checkpoint/run/Checkpoint_Best.pth'
evaluate=True


epochs=20
startEpoch=0
stepEpoch=10

batchSize=16
lr=1e-5
momentum=0.9
weightDecay=5e-4

workers=8

input_size=512
backbone_scale='s'
pretrainedModel='../pretrained_model/resnet101-5d3b4d8f.pth'

gen_psl=True
gen_psl_epoch=5
feature_aug='LF-Uncert'
max_min=True

alpha=0.95
lam=0.6
msk_ratio=0.2
drop_p=0.2

python -m torch.distributed.run --standalone --nnodes=1 --nproc_per_node=2 ../PSScreen_v2.py \
    --post ${post} \
    --printFreq ${printFreq} \
    --dataset ${dataset} \
    --pretrainedModel ${pretrainedModel} \
    --resumeModel ${resumeModel} \
    --evaluate ${evaluate} \
    --epochs ${epochs} \
    --startEpoch ${startEpoch} \
    --stepEpoch ${stepEpoch} \
    --batchSize ${batchSize} \
    --lr ${lr} \
    --momentum ${momentum} \
    --weightDecay ${weightDecay} \
    --workers ${workers} \
    --gen_psl_epoch ${gen_psl_epoch} \
    --input_size ${input_size} \
    --alpha ${alpha} \
    --lam ${lam} \
    --gen_psl ${gen_psl} \
    --gen_psl_epoch ${gen_psl_epoch} \
    --feature_aug ${feature_aug} \
    --max_min ${max_min} \
    --msk_ratio ${msk_ratio} \
    --drop_p ${drop_p} \
