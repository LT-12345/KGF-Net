import torch
from torch import nn
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader
from loader import *  # 自己写的loader代码，数据加载器，有数据增强，初始化，索引等功能

from models.KGF_Net import KGF_Net
from engine import *  # 三个函数 train_one_epoch，text_one_epoch，val_one_epoch
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"  # "0, 1, 2, 3"

from utils import *  # 其中包含多个实用函数和类，主要用于深度学习模型的训练、评估和结果处理。主要用于configs.config_setting
from configs.config_setting import setting_config

import warnings

warnings.filterwarnings("ignore")

# 实验配置
# 可选: 'ndvi_evi' (使用NDVI和EVI), 'ndvi_only' (仅使用NDVI), 'evi_only' (仅使用EVI), 'gndvi_only' (仅使用GNDVI), 'savi_only' (仅使用SAVI), 'no_multimodal' (不使用多模态)
EXPERIMENT_MODE = 'ndvi_evi'


def build_dataloaders(config):
    if EXPERIMENT_MODE == 'ndvi_only':
        print('使用仅NDVI的多模态数据')
        train_dataset = PlantationDataset(data_path=config.data_path, train=True, multimodal_type='ndvi_only')
        val_dataset = PlantationDataset(data_path=config.data_path, train=False, multimodal_type='ndvi_only')
        test_dataset = PlantationDataset(data_path=config.data_path, train=False, test=True, multimodal_type='ndvi_only')
    elif EXPERIMENT_MODE == 'evi_only':
        print('使用仅EVI的多模态数据')
        train_dataset = PlantationDataset(data_path=config.data_path, train=True, multimodal_type='evi_only')
        val_dataset = PlantationDataset(data_path=config.data_path, train=False, multimodal_type='evi_only')
        test_dataset = PlantationDataset(data_path=config.data_path, train=False, test=True, multimodal_type='evi_only')
    elif EXPERIMENT_MODE == 'gndvi_only':
        print('使用仅GNDVI的多模态数据')
        train_dataset = PlantationDataset(data_path=config.data_path, train=True, multimodal_type='gndvi_only')
        val_dataset = PlantationDataset(data_path=config.data_path, train=False, multimodal_type='gndvi_only')
        test_dataset = PlantationDataset(data_path=config.data_path, train=False, test=True, multimodal_type='gndvi_only')
    elif EXPERIMENT_MODE == 'savi_only':
        print('使用仅SAVI的多模态数据')
        train_dataset = PlantationDataset(data_path=config.data_path, train=True, multimodal_type='savi_only')
        val_dataset = PlantationDataset(data_path=config.data_path, train=False, multimodal_type='savi_only')
        test_dataset = PlantationDataset(data_path=config.data_path, train=False, test=True, multimodal_type='savi_only')
    elif EXPERIMENT_MODE == 'ndvi_evi':
        print('使用NDVI和EVI的多模态数据')
        train_dataset = PlantationDataset(data_path=config.data_path, train=True, multimodal_type='ndvi_evi')
        val_dataset = PlantationDataset(data_path=config.data_path, train=False, multimodal_type='ndvi_evi')
        test_dataset = PlantationDataset(data_path=config.data_path, train=False, test=True, multimodal_type='ndvi_evi')
    else:
        print('不使用多模态数据')
        train_dataset = PlantationDataset(data_path=config.data_path, train=True, multimodal_type=None)
        val_dataset = PlantationDataset(data_path=config.data_path, train=False, multimodal_type=None)
        test_dataset = PlantationDataset(data_path=config.data_path, train=False, test=True, multimodal_type=None)

    train_loader = DataLoader(train_dataset,
                              batch_size=config.batch_size,
                              shuffle=True,
                              pin_memory=True,
                              num_workers=config.num_workers)
    val_loader = DataLoader(val_dataset,
                            batch_size=1,
                            shuffle=False,
                            pin_memory=True,
                            num_workers=config.num_workers,
                            drop_last=True)
    test_loader = DataLoader(test_dataset,
                             batch_size=1,
                             shuffle=False,
                             pin_memory=True,
                             num_workers=config.num_workers,
                             drop_last=True)
    return train_loader, val_loader, test_loader

def main(config):
    print('#----------Creating logger----------#')
    sys.path.append(config.work_dir + '/')
    log_dir = os.path.join(config.work_dir, 'log')
    checkpoint_dir = os.path.join(config.work_dir, 'checkpoints')
    latest_checkpoint = os.path.join(checkpoint_dir, f'latest_{EXPERIMENT_MODE}.pth')
    best_checkpoint = os.path.join(checkpoint_dir, f'best_{EXPERIMENT_MODE}.pth')
    outputs = os.path.join(config.work_dir, 'outputs')
    if not os.path.exists(checkpoint_dir):
        os.makedirs(checkpoint_dir)
    if not os.path.exists(outputs):
        os.makedirs(outputs)

    global logger
    logger = get_logger('train', log_dir)

    log_config_info(config, logger)
    
    # 记录实验模式
    logger.info(f'实验模式: {EXPERIMENT_MODE}')

    print('#----------GPU init----------#')
    set_seed(config.seed)
    gpu_ids = [0]
    torch.cuda.empty_cache()

    print('#----------Preparing dataset----------#')
    train_loader, val_loader, test_loader = build_dataloaders(config)

    print('#----------Prepareing Models----------#')
    model_cfg = config.model_config
    
    # 根据实验模式调整模型配置
    if EXPERIMENT_MODE == 'ndvi_only' or EXPERIMENT_MODE == 'evi_only' or EXPERIMENT_MODE == 'gndvi_only' or EXPERIMENT_MODE == 'savi_only':
        model_cfg['ndvi_evi_channels'] = 1  # 仅使用单通道
    elif EXPERIMENT_MODE == 'no_multimodal':
        model_cfg['ndvi_evi_channels'] = 0  # 不使用多模态
    
    model = KGF_Net(num_classes=model_cfg['num_classes'],
                               input_channels=model_cfg['input_channels'],
                               ndvi_evi_channels=model_cfg['ndvi_evi_channels'],
                               c_list=model_cfg['c_list'],
                               split_att=model_cfg['split_att'],
                               bridge=model_cfg['bridge'])

        # Adam优化器不需要特殊参数标记

    model = torch.nn.DataParallel(model.cuda(), device_ids=gpu_ids, output_device=gpu_ids[0])

    print('#----------Prepareing loss, opt, sch and amp----------#')
    criterion = config.criterion
    optimizer = get_optimizer(config, model)
    scheduler = get_scheduler(config, optimizer)
    scaler = GradScaler()

    print('#----------Optimizer Info----------#')
    print(f'Using optimizer: {type(optimizer).__name__}')
    print(f'Optimizer parameters: {optimizer.defaults}')

    print('#----------Set other params----------#')
    min_loss = 999
    start_epoch = 1
    min_epoch = 1

    if os.path.exists(latest_checkpoint):
        print('#----------Resume Model and Other params----------#')
        checkpoint = torch.load(latest_checkpoint, map_location=torch.device('cpu'))
        model.module.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        saved_epoch = checkpoint['epoch']
        start_epoch += saved_epoch
        min_loss, min_epoch, loss = checkpoint['min_loss'], checkpoint['min_epoch'], checkpoint['loss']

        log_info = f'resuming model from {latest_checkpoint}. resume_epoch: {saved_epoch}, min_loss: {min_loss:.4f}, min_epoch: {min_epoch}, loss: {loss:.4f}'
        logger.info(log_info)

    print('#----------Training----------#')
    for epoch in range(start_epoch, config.epochs + 1):

        torch.cuda.empty_cache()

        train_one_epoch(
            train_loader,
            model,
            criterion,
            optimizer,
            scheduler,
            epoch,
            logger,
            config,
            scaler=scaler
        )

        loss = val_one_epoch(
            val_loader,
            model,
            criterion,
            epoch,
            logger,
            config
        )

        if loss < min_loss:
            # 添加实验模式标识到保存的模型名称中
            model_save_path = best_checkpoint
            torch.save(model.module.state_dict(), model_save_path)
            min_loss = loss
            min_epoch = epoch

        torch.save(
            {
                'epoch': epoch,
                'min_loss': min_loss,
                'min_epoch': min_epoch,
                'loss': loss,
                'model_state_dict': model.module.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
            }, latest_checkpoint)

    if os.path.exists(best_checkpoint):
        print('#----------Testing----------#')
        best_weight = torch.load(best_checkpoint, map_location=torch.device('cpu'))
        model.module.load_state_dict(best_weight)
        loss = test_one_epoch(
            test_loader,
            model,
            criterion,
            logger,
            config,
        )
        archived_best_checkpoint = os.path.join(checkpoint_dir, f'best_{EXPERIMENT_MODE}-epoch{min_epoch}-loss{min_loss:.4f}.pth')
        if os.path.exists(archived_best_checkpoint):
            os.remove(archived_best_checkpoint)
        os.rename(best_checkpoint, archived_best_checkpoint)


if __name__ == '__main__':
    config = setting_config
    main(config)