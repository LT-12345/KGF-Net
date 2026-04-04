import h5py
import numpy as np
import imageio
from scipy.ndimage import zoom, rotate
from skimage.transform import resize
import glob
import random
from PIL import Image
import torch
from torch.utils.data import Dataset
import imageio
from scipy.ndimage import gaussian_filter
import torch.nn as nn
import torch.nn.init as init
import os
import pandas as pd

# 尝试导入GDAL，如果失败则使用PIL
try:
    from osgeo import gdal
    USE_GDAL = True
    print("使用 GDAL 读取 TIF 文件")
except ImportError:
    USE_GDAL = False
    print("GDAL 未安装，使用 PIL 读取 TIF 文件")

# Parameters
height = 256  # 输入模型的图像尺寸
width = 256  # 输入模型的图像尺寸
channels = 3  # RGB通道数
ndvi_evi_channels = 2  # NDVI和EVI双通道

# 数据集分割比例（将根据实际文件数量自动计算）
train_ratio = 0.6  # 60% 用于训练
val_ratio = 0.2    # 20% 用于验证
test_ratio = 0.2   # 20% 用于测试

Image.MAX_IMAGE_PIXELS = None  # 或者设置为一个较大的值，比如1000000000

# 读取TIF图像
def read_tif(file_path):
    """读取TIF格式的图像"""
    try:
        if USE_GDAL:
            # 使用GDAL读取
            dataset = gdal.Open(file_path)
            if dataset is None:
                print(f"无法打开文件: {file_path}")
                return None
            # 读取第一个波段
            band = dataset.GetRasterBand(1)
            data = band.ReadAsArray()
            dataset = None  # 关闭文件
        else:
            # 使用PIL读取
            img = Image.open(file_path)
            data = np.array(img)
        
        # 如果是3通道RGB图像，转换为灰度图（取第一个通道或平均值）
        if len(data.shape) == 3:
            # 取第一个通道作为NDVI/EVI数据
            # 或者可以使用 data = np.mean(data, axis=2) 取平均值
            data = data[:, :, 0]
            
        return data
    except Exception as e:
        print(f"读取TIF文件出错 {file_path}: {e}")
        return None

# 准备数据集
Tr_list = glob.glob("Images/*.png")  # 图像存储文件夹

# 根据实际文件数量计算数据集大小
total_images = len(Tr_list)
train_number = int(total_images * train_ratio)
val_number = int(total_images * val_ratio)
test_number = total_images - train_number - val_number  # 剩余的都给测试集
all = total_images

print('=' * 50)
print(f'总图像数量: {total_images}')
print(f'训练集: {train_number} ({train_ratio*100:.0f}%)')
print(f'验证集: {val_number} ({val_ratio*100:.0f}%)')
print(f'测试集: {test_number} ({test_ratio*100:.0f}%)')
print('=' * 50)

# 初始化数据数组
data_all = np.zeros([all, height, width, channels])
multimodal_all = np.zeros([all, height, width, ndvi_evi_channels])  # NDVI和EVI双通道
label_all = np.zeros([all, height, width])

# NDVI和EVI文件夹路径
NDVI_folder = "NDVI"
EVI_folder = "EVI"

# 随机打乱数据集索引
random.shuffle(Tr_list)

# 随机旋转和翻转
def random_rot_flip(image, label):
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    return image, label
 # 随机角度旋转
def random_rotate(image, label):
    angle = np.random.randint(-20, 20)
    image = rotate(image, angle, reshape=False, order=3)
    label = rotate(label, angle, reshape=False, order=0)
    return image, label


class SpatialGroupEnhance(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.weight = nn.Parameter(torch.zeros(1, groups, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, groups, 1, 1))
        self.sig = nn.Sigmoid()
        self.init_weights()

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)

    def forward(self, x):
        b, c, h, w = x.shape
        x = x.view(b * self.groups, -1, h, w)  # bs*g,dim//g,h,w
        xn = x * self.avg_pool(x)  # bs*g,dim//g,h,w
        xn = xn.sum(dim=1, keepdim=True)  # bs*g,1,h,w

        t = xn.view(b * self.groups, -1)  # bs*g,h*w

        t = t - t.mean(dim=1, keepdim=True)  # bs*g,h*w
        std = t.std(dim=1, keepdim=True) + 1e-5
        t = t / std  # bs*g,h*w
        t = t.view(b, self.groups, h, w)  # bs,g,h*w

        t = t * self.weight + self.bias  # bs,g,h*w
        t = t.view(b * self.groups, 1, h, w)  # bs*g,1,h*w
        x = x * self.sig(t)
        x = x.view(b, c, h, w)

        return x

# 数据增强函数
def data_augmentation(image, label):
    # 随机旋转和翻转图像和标签
    k = np.random.randint(0, 4)
    image = np.rot90(image, k)
    label = np.rot90(label, k)
    axis = np.random.randint(0, 2)
    image = np.flip(image, axis=axis).copy()
    label = np.flip(label, axis=axis).copy()
    
    # 添加亮度调整 - 仅应用于图像，不应用于标签
    if np.random.random() > 0.5:
        # 亮度因子：0.7-1.3之间的随机值
        brightness_factor = np.random.uniform(0.7, 1.3)
        image = image * brightness_factor
        # 确保像素值在有效范围内
        image = np.clip(image, 0, 1) if image.max() <= 1 else np.clip(image, 0, 255)
    
    # 添加对比度调整 - 仅应用于图像，不应用于标签
    if np.random.random() > 0.5:
        # 对比度因子：0.7-1.3之间的随机值
        contrast_factor = np.random.uniform(0.7, 1.3)
        mean = np.mean(image, axis=(0, 1))
        image = (image - mean) * contrast_factor + mean
        # 确保像素值在有效范围内
        image = np.clip(image, 0, 1) if image.max() <= 1 else np.clip(image, 0, 255)
    
    return image, label

print('\n开始读取和处理图像...')
for idx in range(len(Tr_list)):
    if (idx + 1) % 100 == 0 or idx == 0:
        print(f'处理进度: {idx + 1}/{len(Tr_list)} ({(idx+1)/len(Tr_list)*100:.1f}%)')
    img = imageio.v2.imread(Tr_list[idx])
    img_resized = resize(img, (height, width, channels), mode='reflect', anti_aliasing=True)
    
    # 提取文件名（不含扩展名）
    b = Tr_list[idx]
    b = b[-8:-4]  # 获取文件编号，如 "0001"
    
    # 读取对应的mask
    add = f"masks/{b}.png"
    img2 = imageio.v2.imread(add)
    img2_resized = resize(img2, (height, width), mode='reflect', preserve_range=True)
    
    # 读取对应的NDVI和EVI TIF文件
    ndvi_path = os.path.join(NDVI_folder, f"{b}.tif")
    evi_path = os.path.join(EVI_folder, f"{b}.tif")
    
    # 读取NDVI和EVI数据
    ndvi_data = read_tif(ndvi_path)
    evi_data = read_tif(evi_path)
    
    # 如果文件不存在，使用零值填充
    if ndvi_data is None:
        print(f"警告: NDVI文件不存在 {ndvi_path}，使用零值填充")
        ndvi_data = np.zeros((height, width))
    else:
        # 调整NDVI图像大小
        ndvi_data = resize(ndvi_data, (height, width), mode='reflect', preserve_range=True, anti_aliasing=True)
    
    if evi_data is None:
        print(f"警告: EVI文件不存在 {evi_path}，使用零值填充")
        evi_data = np.zeros((height, width))
    else:
        # 调整EVI图像大小
        evi_data = resize(evi_data, (height, width), mode='reflect', preserve_range=True, anti_aliasing=True)
    
    # 归一化NDVI和EVI数据到[0, 1]范围
    # 您的TIF文件是uint8格式，范围是[0, 255]，需要归一化到[0, 1]
    ndvi_normalized = ndvi_data.astype(np.float32) / 255.0
    evi_normalized = evi_data.astype(np.float32) / 255.0
    
    # 确保数值在[0, 1]范围内
    ndvi_normalized = np.clip(ndvi_normalized, 0, 1)
    evi_normalized = np.clip(evi_normalized, 0, 1)
    
    # 组合NDVI和EVI为双通道数据
    ndvi_evi_combined = np.stack([ndvi_normalized, evi_normalized], axis=-1)
    
    # 应用数据增强
    augmented_sample = data_augmentation(img_resized, img2_resized)
    
    # 存储数据
    data_all[idx, :, :, :] = augmented_sample[0]
    multimodal_all[idx, :, :, :] = ndvi_evi_combined
    label_all[idx, :, :] = augmented_sample[1]

print('Reading your dataset finished')

# 制作训练、验证和测试集
Train_img = data_all[0:train_number, :, :, :]
Train_ndvi_evi = multimodal_all[0:train_number, :, :, :]
Validation_img = data_all[train_number:train_number + val_number, :, :, :]
Validation_ndvi_evi = multimodal_all[train_number:train_number + val_number, :, :, :]
Test_img = data_all[train_number + val_number:all, :, :, :]
Test_ndvi_evi = multimodal_all[train_number + val_number:all, :, :, :]

Train_mask = label_all[0:train_number, :, :]
Validation_mask = label_all[train_number:train_number + val_number, :, :]
Test_mask = label_all[train_number + val_number:all, :, :]

# 保存数据集 - 使用NDVI和EVI
np.save('data_train.npy', Train_img)
np.save('ndvi_evi_train.npy', Train_ndvi_evi)
np.save('data_test.npy', Test_img)
np.save('ndvi_evi_test.npy', Test_ndvi_evi)
np.save('data_val.npy', Validation_img)
np.save('ndvi_evi_val.npy', Validation_ndvi_evi)
np.save('mask_train.npy', Train_mask)
np.save('mask_test.npy', Test_mask)
np.save('mask_val.npy', Validation_mask)

print('使用NDVI和EVI双通道的数据集已保存，文件名为ndvi_evi_*.npy')
print(f'训练集: {Train_img.shape}, NDVI_EVI: {Train_ndvi_evi.shape}')
print(f'验证集: {Validation_img.shape}, NDVI_EVI: {Validation_ndvi_evi.shape}')
print(f'测试集: {Test_img.shape}, NDVI_EVI: {Test_ndvi_evi.shape}')


