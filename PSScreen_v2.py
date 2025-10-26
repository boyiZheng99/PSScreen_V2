import os
import sys
import time
import logging
import numpy as np
import pandas as pd
import math
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
import torch.optim
import torch.optim.lr_scheduler as lr_scheduler

from model.PSScreen_v2 import PSScreen_v2
from utils.loss import  Partial_KLDivergenceLoss, MMDLoss, Partial_BCELoss
from utils.helper import get_word_file
from utils.checkpoint import load_pretrained_model, save_checkpoint
from datasets.dataloader import test_dataloader, valid_dataloader, Distributed_Balanced_dataloader
from utils.validation_dist import evaluate, AverageMeter
from mydata_config import arg_parse, logger, show_args
from torch.nn.parallel import DataParallel
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP



def distributed_set():
    dist.init_process_group(backend='nccl')
    world_size=dist.get_world_size()
    rank=dist.get_rank()
    return world_size,rank

def main(world_size, rank):

    local_rank = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local_rank)
    verbose = rank == 0  # print only on global_rank==0


    # Argument Parse
    args = arg_parse()

    # Bulid Logger
    formatter = logging.Formatter('%(asctime)s %(levelname)-8s %(message)s')
    file_path = 'exp/log/{}.log'.format(args.post)

    file_handler = logging.FileHandler(file_path)
    file_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # Show Argument
    show_args(args)

    if verbose:
        logger.info("==> Creating dataloader...")

    # Create dataloader
    train_loader = Distributed_Balanced_dataloader(args,world_size,rank)
    test_loader = test_dataloader(args)
    valid_loader = valid_dataloader(args)

    if verbose:
        logger.info("==> Done!\n")

    # Load the network
    logger.info("==> Loading the network...")

    WordFile = get_word_file()  #load disease description embedding
    model = PSScreen_v2(WordFile,
                 classNum=args.classNum,alpha=args.alpha,feature_aug=args.feature_aug, mask_ratio=args.msk_ratio, drop_p=args.drop_p)

    print(model)

    if args.pretrainedModel != 'None':    
        if verbose:
            logger.info("==> Loading pretrained model...")
            model = load_pretrained_model(model, args)     #loading pretrained backbone

    
    model.cuda()

    if verbose:
        logger.info("==> Done!\n")

    criterion = {
                 'BCELoss': Partial_BCELoss(reduce=True, size_average=True).cuda(), #partial BCELoss for supervision on known classes and pseudo label supervision
                 'KLloss': Partial_KLDivergenceLoss().cuda(), #consistency loss between the preds of the known classes
                 'MMD_Loss': MMDLoss().cuda() #consistency loss between the disease-aware features 
                 }


    optimizer = torch.optim.AdamW((param for name, param in model.named_parameters() if ('dsu' not in name)),
                                    lr=args.lr, weight_decay=args.weightDecay)  #Optimizer for image encoder, semantic decoupling, and classifier

    dsu_params = [param for name, param in model.named_parameters() if 'dsu' in name]

    if not (len(dsu_params) == 0):
        optimizer_dsu = torch.optim.AdamW((param for name, param in model.named_parameters() if ('dsu' in name )),
                                        lr=1e-5,
                                        )  #Optimzer for Sigma_mu and Sigma_sigma
    else:
        optimizer_dsu = None

    scheduler = lr_scheduler.StepLR(optimizer, step_size=args.stepEpoch, gamma=0.1)

    best_f1=0
    isBest=None

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)  #Distributed Parallel

    if args.resumeModel != 'None':  #Loading resume model
        if verbose:
            logger.info("==> Loading checkpoint...")
        checkpoint = torch.load(args.resumeModel, map_location='cpu')
        args.startEpoch = checkpoint['best_epoch']
        model.load_state_dict(checkpoint['state_dict'])

        if verbose:
            logger.info("==> Checkpoint epoch: {0}".format(args.startEpoch))

    if args.evaluate:
        evaluate(test_loader, verbose, model, args, False, True)
        return



    for epoch in range(args.startEpoch, args.startEpoch + args.epochs):
        
    
        Train(train_loader, verbose, model, criterion, optimizer, optimizer_dsu, args, scheduler, epoch)
        
        seen_dataset_overall_result = evaluate(valid_loader, verbose, model, args, True, False)   #Validation
        
        if epoch>=args.gen_psl_epoch:
            valid_overall_f1 = seen_dataset_overall_result['f1']
            isBest, best_f1 = valid_overall_f1 > best_f1, max(valid_overall_f1, best_f1)
            if isBest:
                best_epoch = epoch
            if verbose:
                save_checkpoint(args, {'best_epoch': best_epoch, 'state_dict': model.state_dict(), 'best_f1': best_f1},
                                isBest)     #Saving best checkpoint      
                logger.info('[Best] [Epoch{0}]: Best f1 is {1:.3f}'.format((best_epoch), best_f1))

        scheduler.step()


    best_checkpoints = 'exp/checkpoint/{0}/Checkpoint_Best.pth'.format(args.post)

    if verbose:
        logger.info('... loading pretrained weights from %s' % best_checkpoints)
        checkpoint = torch.load(best_checkpoints, map_location='cpu')
        model.load_state_dict(checkpoint['state_dict'])
        best_epoch = checkpoint['best_epoch']  
        logger.info(f'model performs best on validset in epoch{best_epoch}')
        evaluate(test_loader, verbose, model, args, False, True)


def Train(train_loader, verbose, model, criterion, optimizer, optimizer_dsu, args, scheduler,epoch):

    loss, L_known_T, L_known_S2, L_unknown_S1, L_unknown_S2, L_KL, L_MMD, L_adv = AverageMeter(), AverageMeter(), AverageMeter(),AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter(), AverageMeter()
    batch_time, data_time = AverageMeter(), AverageMeter()

    if verbose:
        logger.info("=========================================")
    end = time.time()
    best_f1 = 0.0
    for batchIndex, (input, target) in enumerate(train_loader):
        input, target = input.cuda(), target.float().cuda()

        # Log time of loading data
        data_time.update(time.time() - end)
        # Forward

        for n, p in model.named_parameters():
            if 'dsu' not in n:
                p.requires_grad = True
            else:
                p.requires_grad = False

        model.train()
        if args.gen_psl: 
            if epoch>=args.gen_psl_epoch:
                y_hat, y_bar, y_tilde, y_psd, f, f_bar = model(input,target)
            else:
                y_hat, y_bar, y_tilde, f, f_bar = model(input)
                y_psd = None

        else:
            y_hat, y_bar, y_tilde, f, f_bar = model(input)
            y_psd = None
            
        loss_known_T = criterion['BCELoss'](y_hat, target)
        loss_known_S2 = criterion['BCELoss'](y_bar, target)  #Compute partial BCELoss on known classes for Teacher and Student2 branch

        if y_psd is not None:
            loss_unknown_S2 = args.lam * criterion['BCELoss'](y_bar, y_psd.detach())
            loss_unknown_S1  = args.lam * criterion['BCELoss'](y_tilde, y_psd.detach())  #Compute pseudo supervision loss for Student1 and Student2 branches
        else:
            loss_unknown_S2 = 0*loss_known_T
            loss_unknown_S1 = 0*loss_known_T

        loss_KL = criterion['KLloss'](y_bar, y_hat, target)  #Computer KL loss for known classes between Teacher and Student2 branches
        loss_MMD =criterion['MMD_Loss'](f,f_bar)  #Computer MMD loss for disease-aware vectors
        loss_ = loss_known_T + loss_known_S2 +  loss_unknown_S1 + loss_unknown_S2  + loss_KL + 0.05 * loss_MMD



        loss.update(loss_.item(), input.size(0))
        L_known_T.update(loss_known_T .item(),input.size(0))
        L_known_S2.update(loss_known_S2.item(),input.size(0))
        L_unknown_S1.update(loss_unknown_S1.item(),input.size(0))
        L_unknown_S2.update(loss_unknown_S2.item(),input.size(0))
        L_KL.update(loss_KL.item(),input.size(0))
        L_MMD.update(loss_MMD.item(),input.size(0))
        # Backward
        loss_.backward()
        optimizer.step()
        optimizer.zero_grad()


        for param in model.parameters():
            param.requires_grad = True

        model.train()
        model.module.backbone.eval()
        model.module.classifiers.eval()
        model.module.backbone.dsu.train()

        if args.max_min:  # if iterative max-min optimization, conduct maximization process
            if args.gen_psl: 
                if epoch>=args.gen_psl_epoch:
                    y_hat, y_bar, y_tilde, y_psd, f, f_bar= model(input,target)
                else:
                    y_hat, y_bar, y_tilde, f, f_bar = model(input)
                    y_psd = None

            else:
                y_hat, y_bar, y_tilde, f, f_bar = model(input)
                y_psd = None

            loss_adv = criterion['BCELoss'](y_bar, target)

     
            loss_adv.backward()
            optimizer_dsu.step()
            optimizer_dsu.zero_grad()

        else:
            loss_adv  = 0 * loss_known_T


        L_adv.update(loss_adv.item(), input.size(0))

        # Log time of batch
        batch_time.update(time.time() - end)
        end = time.time()

        if verbose: 
            if batchIndex % args.printFreq == 0:
                logger.info('[Train] [Epoch {0}]: [{1}/{2}] Batch Time {batch_time.avg:.3f} Data Time {data_time.avg:.3f} Learn Rate {lr:.6f}\n'
                            '\t\t\t\t\toverall Loss {loss.avg:.4f} L_known_T {L_known_T.avg:.4f} L_known_S2 {L_known_S2.avg:.4f} L_unknown_S1 {L_unknown_S1.avg:.8f} L_unknown_S2 {L_unknown_S2.avg:.8f} L_KL {L_KL.avg:.8f} L_MMD {L_MMD.avg:.8f}\n' 
                            '\t\t\t\t\tadv L_adv {L_adv.avg:.8f}'.format(
                            epoch, batchIndex, len(train_loader), batch_time=batch_time, data_time=data_time, lr=optimizer.param_groups[0]['lr'],
                            loss=loss, L_known_T = L_known_T, L_known_S2 = L_known_S2, L_unknown_S1 = L_unknown_S1, L_unknown_S2 = L_unknown_S2, L_KL = L_KL, L_MMD = L_MMD, L_adv = L_adv))
                sys.stdout.flush()
    
        if batchIndex==len(train_loader):
            break

if __name__ == "__main__":

    world_size,rank=distributed_set()
    main(world_size, rank)

