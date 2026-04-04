import numpy as np
from tqdm import tqdm
import torch
from torch.cuda.amp import autocast as autocast
from sklearn.metrics import confusion_matrix
from utils import save_imgs
import os  # 添加os模块导入
import cv2
from FReSCO import FReSCO

#该函数接受多个参数，
# 包括数据加载器 (train_loader)、
# 模型 (model)、
# 损失函数 (criterion)、
# 优化器 (optimizer)、
# 学习率调度器 (scheduler)、
# 当前epoch数 (epoch)、
# 日志记录器 (logger) 和
# 配置对象 (config)。
#scaler: 用于混合精度训练的缩放器（可选）
def train_one_epoch(train_loader,
                    model,
                    criterion, 
                    optimizer, 
                    scheduler,
                    epoch, 
                    logger, 
                    config, 
                    scaler=None):
    '''
    train model for one epoch
    '''
    # switch to train mode
    model.train() 
    
    # 清空 CUDA 缓存
    torch.cuda.empty_cache()

    loss_list = []

    for iter, data in enumerate(train_loader):
        optimizer.zero_grad()
        images, targets, ndvi_evi = data
        images = images.cuda(non_blocking=True).float()
        targets = targets.cuda(non_blocking=True).float()
        ndvi_evi = ndvi_evi.cuda(non_blocking=True).float()
        
        # 确保数据在[0,1]范围内
        images = torch.clamp(images, 0, 1)
        targets = torch.clamp(targets, 0, 1)
        ndvi_evi = torch.clamp(ndvi_evi, 0, 1)
        
        # 计算边界掩码（如果使用 FReSCO）
        if isinstance(optimizer, FReSCO):
            # 使用sobel算子检测边界
            edge = torch.zeros_like(targets)
            for i in range(targets.size(0)):
                mask = targets[i].cpu().numpy()
                dx = cv2.Sobel(mask, cv2.CV_32F, 1, 0, ksize=3)
                dy = cv2.Sobel(mask, cv2.CV_32F, 0, 1, ksize=3)
                edge[i] = torch.from_numpy((dx**2 + dy**2)**0.5).cuda()
            
            # 更新模型参数的边界掩码
            for name, param in model.named_parameters():
                if hasattr(param, '_boundary_mask'):
                    param._boundary_mask = edge
        
        # 正常的训练流程
        if config.amp:
            with autocast():
                out = model(images, ndvi_evi)
                loss = criterion(out, targets)      
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            out = model(images, ndvi_evi)
            loss = criterion(out, targets)
            loss.backward()
            optimizer.step()
        
        loss_list.append(loss.item())

        now_lr = optimizer.state_dict()['param_groups'][0]['lr']
        if iter % config.print_interval == 0:
            log_info = f'train: epoch {epoch}, iter:{iter}, loss: {np.mean(loss_list):.4f}, lr: {now_lr}'
            print(log_info)
            logger.info(log_info)
    scheduler.step()


def val_one_epoch(test_loader,
                    model,
                    criterion, 
                    epoch, 
                    logger,
                    config):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    with torch.no_grad():
        for data in tqdm(test_loader):
            img, msk, ndvi_evi = data
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()
            ndvi_evi = ndvi_evi.cuda(non_blocking=True).float()
            
            # 确保数据在[0,1]范围内
            img = torch.clamp(img, 0, 1)
            msk = torch.clamp(msk, 0, 1)
            ndvi_evi = torch.clamp(ndvi_evi, 0, 1)
            
            out = model(img, ndvi_evi)
            loss = criterion(out, msk)
            loss_list.append(loss.item())
            gts.append(msk.squeeze(1).cpu().detach().numpy())
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 

    if epoch % config.val_interval == 0:
        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}, miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    else:
        log_info = f'val epoch: {epoch}, loss: {np.mean(loss_list):.4f}'
        print(log_info)
        logger.info(log_info)
    
    return np.mean(loss_list)


def test_one_epoch(test_loader,
                    model,
                    criterion,
                    logger,
                    config,
                    test_data_name=None):
    # switch to evaluate mode
    model.eval()
    preds = []
    gts = []
    loss_list = []
    with torch.no_grad():
        for i, data in enumerate(tqdm(test_loader)):
            img, msk, ndvi_evi = data
            # 确保数据类型为 float32
            img = img.cuda(non_blocking=True).float()
            msk = msk.cuda(non_blocking=True).float()
            ndvi_evi = ndvi_evi.cuda(non_blocking=True).float()
            
            out = model(img, ndvi_evi)
            loss = criterion(out, msk)
            loss_list.append(loss.item())
            msk = msk.squeeze(1).cpu().detach().numpy()
            gts.append(msk)
            if type(out) is tuple:
                out = out[0]
            out = out.squeeze(1).cpu().detach().numpy()
            preds.append(out) 
            save_imgs(img, msk, out, i, config.work_dir + 'outputs/', config.datasets, config.threshold, test_data_name=test_data_name)

        preds = np.array(preds).reshape(-1)
        gts = np.array(gts).reshape(-1)

        y_pre = np.where(preds>=config.threshold, 1, 0)
        y_true = np.where(gts>=0.5, 1, 0)

        confusion = confusion_matrix(y_true, y_pre)
        TN, FP, FN, TP = confusion[0,0], confusion[0,1], confusion[1,0], confusion[1,1] 

        accuracy = float(TN + TP) / float(np.sum(confusion)) if float(np.sum(confusion)) != 0 else 0
        sensitivity = float(TP) / float(TP + FN) if float(TP + FN) != 0 else 0
        specificity = float(TN) / float(TN + FP) if float(TN + FP) != 0 else 0
        f1_or_dsc = float(2 * TP) / float(2 * TP + FP + FN) if float(2 * TP + FP + FN) != 0 else 0
        miou = float(TP) / float(TP + FP + FN) if float(TP + FP + FN) != 0 else 0

        if test_data_name is not None:
            log_info = f'test_datasets_name: {test_data_name}'
            print(log_info)
            logger.info(log_info)
        log_info = f'test of best model, loss: {np.mean(loss_list):.4f},miou: {miou}, f1_or_dsc: {f1_or_dsc}, accuracy: {accuracy}, \
                specificity: {specificity}, sensitivity: {sensitivity}, confusion_matrix: {confusion}'
        print(log_info)
        logger.info(log_info)

    return np.mean(loss_list)