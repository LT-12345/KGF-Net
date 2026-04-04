import numpy as np
import torch
from torch.utils.data import Dataset
import os
import cv2
import random
import albumentations as A
from albumentations.pytorch import ToTensorV2

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

class PlantationDataset(Dataset):
    def __init__(self, data_path, train=True, test=False, multimodal_type='ndvi_evi'):
        """
        数据加载器
        
        参数:
            data_path: 数据路径
            train: 是否为训练集
            test: 是否为测试集
            multimodal_type: 多模态数据类型，可选值：
                - 'ndvi_evi': 使用NDVI和EVI两个通道
                - 'ndvi_only': 仅使用NDVI通道
                - 'evi_only': 仅使用EVI通道
                - 'gndvi_only': 仅使用GNDVI通道
                - 'savi_only': 仅使用SAVI通道
                - None: 不使用多模态数据
        """
        self.data_path = data_path
        self.train = train
        self.test = test
        self.multimodal_type = multimodal_type
        
        if self.train:
            self.img = np.load(os.path.join(self.data_path, 'data_train.npy'))
            self.mask = np.load(os.path.join(self.data_path, 'mask_train.npy'))
            
            # 根据多模态类型加载不同的数据
            if multimodal_type == 'ndvi_evi':
                self.ndvi_evi = np.load(os.path.join(self.data_path, 'ndvi_evi_train.npy'))
            elif multimodal_type == 'ndvi_only':
                self.ndvi_only = np.load(os.path.join(self.data_path, 'ndvi_only_train.npy'))
            elif multimodal_type == 'evi_only':
                self.evi_only = np.load(os.path.join(self.data_path, 'evi_only_train.npy'))
            elif multimodal_type == 'gndvi_only':
                self.gndvi_only = np.load(os.path.join(self.data_path, 'gndvi_only_train.npy'))
            elif multimodal_type == 'savi_only':
                self.savi_only = np.load(os.path.join(self.data_path, 'savi_only_train.npy'))
                
        elif self.test:
            self.img = np.load(os.path.join(self.data_path, 'data_test.npy'))
            self.mask = np.load(os.path.join(self.data_path, 'mask_test.npy'))
            
            # 根据多模态类型加载不同的数据
            if multimodal_type == 'ndvi_evi':
                self.ndvi_evi = np.load(os.path.join(self.data_path, 'ndvi_evi_test.npy'))
            elif multimodal_type == 'ndvi_only':
                self.ndvi_only = np.load(os.path.join(self.data_path, 'ndvi_only_test.npy'))
            elif multimodal_type == 'evi_only':
                self.evi_only = np.load(os.path.join(self.data_path, 'evi_only_test.npy'))
            elif multimodal_type == 'gndvi_only':
                self.gndvi_only = np.load(os.path.join(self.data_path, 'gndvi_only_test.npy'))
            elif multimodal_type == 'savi_only':
                self.savi_only = np.load(os.path.join(self.data_path, 'savi_only_test.npy'))
                
        else:
            self.img = np.load(os.path.join(self.data_path, 'data_val.npy'))
            self.mask = np.load(os.path.join(self.data_path, 'mask_val.npy'))
            
            # 根据多模态类型加载不同的数据
            if multimodal_type == 'ndvi_evi':
                self.ndvi_evi = np.load(os.path.join(self.data_path, 'ndvi_evi_val.npy'))
            elif multimodal_type == 'ndvi_only':
                self.ndvi_only = np.load(os.path.join(self.data_path, 'ndvi_only_val.npy'))
            elif multimodal_type == 'evi_only':
                self.evi_only = np.load(os.path.join(self.data_path, 'evi_only_val.npy'))
            elif multimodal_type == 'gndvi_only':
                self.gndvi_only = np.load(os.path.join(self.data_path, 'gndvi_only_val.npy'))
            elif multimodal_type == 'savi_only':
                self.savi_only = np.load(os.path.join(self.data_path, 'savi_only_val.npy'))

        self.length = self.img.shape[0]
        print(f"数据集大小: {self.length}，多模态类型: {multimodal_type}")

        # 数据增强
        if self.train:
            self.transform = A.Compose([
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
                A.ShiftScaleRotate(shift_limit=0.0625, scale_limit=0.1, rotate_limit=45, p=0.5),
                A.RandomBrightnessContrast(p=0.5),
                A.OneOf([
                    A.ElasticTransform(alpha=120, sigma=120 * 0.05, alpha_affine=120 * 0.03, p=0.5),
                    A.GridDistortion(p=0.5),
                    A.OpticalDistortion(distort_limit=1, shift_limit=0.5, p=0.5),
                ], p=0.3),
                ToTensorV2()
            ])
        else:
            self.transform = A.Compose([
                ToTensorV2()
            ])

    def __getitem__(self, idx):
        img = self.img[idx]
        mask = self.mask[idx]
        
        # 确保图像是3通道的
        if len(img.shape) == 2:
            img = np.expand_dims(img, axis=2)
            img = np.repeat(img, 3, axis=2)
        
        # 确保掩码是单通道的
        if len(mask.shape) > 2:
            mask = mask[:, :, 0]
        
        # 二值化掩码
        mask = (mask > 127).astype(np.float32)
        
        # 准备多模态数据
        if self.multimodal_type == 'ndvi_evi':
            ndvi_evi = self.ndvi_evi[idx]
            # 应用数据增强
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask'].unsqueeze(0)
            # 将ndvi_evi转换为tensor
            ndvi_evi = torch.from_numpy(ndvi_evi.transpose(2, 0, 1)).float()
            return img, mask, ndvi_evi
            
        elif self.multimodal_type == 'ndvi_only':
            ndvi_only = self.ndvi_only[idx]
            # 应用数据增强
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask'].unsqueeze(0)
            # 将ndvi_only转换为tensor
            ndvi_only = torch.from_numpy(ndvi_only.transpose(2, 0, 1)).float()
            return img, mask, ndvi_only
            
        elif self.multimodal_type == 'evi_only':
            evi_only = self.evi_only[idx]
            # 应用数据增强
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask'].unsqueeze(0)
            # 将evi_only转换为tensor
            evi_only = torch.from_numpy(evi_only.transpose(2, 0, 1)).float()
            return img, mask, evi_only
            
        elif self.multimodal_type == 'gndvi_only':
            gndvi_only = self.gndvi_only[idx]
            # 应用数据增强
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask'].unsqueeze(0)
            # 将gndvi_only转换为tensor
            gndvi_only = torch.from_numpy(gndvi_only.transpose(2, 0, 1)).float()
            return img, mask, gndvi_only
            
        elif self.multimodal_type == 'savi_only':
            savi_only = self.savi_only[idx]
            # 应用数据增强
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask'].unsqueeze(0)
            # 将savi_only转换为tensor
            savi_only = torch.from_numpy(savi_only.transpose(2, 0, 1)).float()
            return img, mask, savi_only
            
        else:  # 不使用多模态数据
            # 应用数据增强
            transformed = self.transform(image=img, mask=mask)
            img = transformed['image']
            mask = transformed['mask'].unsqueeze(0)
            # 返回None作为多模态数据的占位符
            return img, mask, None

    def __len__(self):
        return self.length

    
    
    
    
    