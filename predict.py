import os
import sys
import cv2
import numpy as np
import torch
from torchvision import transforms
from tqdm import tqdm
import argparse
import matplotlib.pyplot as plt

# 添加当前目录到系统路径，确保能找到模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 尝试不同的导入方式
try:
    from models.KGF_Net import LightNestedUNet, NestedUNet, set_seed, SegmentationDataset
except ImportError:
    try:
        # 如果当前目录下有KGF_Net.py
        from KGF_Net import LightNestedUNet, NestedUNet, set_seed, SegmentationDataset
    except ImportError:
        # 如果脚本与模型文件在同一目录
        print("尝试从当前目录导入模型...")
        current_dir = os.path.dirname(os.path.abspath(__file__))
        for root, dirs, files in os.walk(current_dir):
            if "KGF_Net.py" in files:
                model_dir = root
                if model_dir not in sys.path:
                    sys.path.append(model_dir)
                print(f"找到模型文件: {os.path.join(model_dir, 'KGF_Net.py')}")
                from KGF_Net import LightNestedUNet, NestedUNet, set_seed, SegmentationDataset
                break
        else:
            raise ImportError("无法找到KGF_Net模块，请确保您的项目结构正确")

def parse_args():
    parser = argparse.ArgumentParser(description='KGF_Net模型预测脚本')
    parser.add_argument('--model_path', type=str, required=True, help='模型权重文件路径')
    parser.add_argument('--data_dir', type=str, default='无人机+卫星图标签和源图', help='数据目录')
    parser.add_argument('--img_dir', type=str, default='jpg', help='输入图像目录（相对于data_dir）')
    parser.add_argument('--output_dir', type=str, default='predictions', help='输出预测结果的目录')
    parser.add_argument('--use_light_model', action='store_true', help='使用轻量级模型')
    parser.add_argument('--batch_size', type=int, default=4, help='批量大小')
    parser.add_argument('--img_size', type=int, default=256, help='输入图像大小')
    parser.add_argument('--threshold', type=float, default=0.5, help='分割阈值')
    parser.add_argument('--gpu', action='store_true', help='使用GPU进行预测')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    parser.add_argument('--visualize', action='store_true', help='可视化预测结果')
    return parser.parse_args()

def predict():
    # 解析命令行参数
    args = parse_args()
    
    # 设置随机种子确保可重复性
    set_seed(args.seed)
    
    # 设置设备(GPU/CPU)
    device = torch.device('cuda' if torch.cuda.is_available() and args.gpu else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 图片目录和mask目录路径
    img_dir = os.path.join(args.data_dir, args.img_dir)
    if not os.path.exists(img_dir):
        raise ValueError(f"图像目录不存在: {img_dir}")
    
    # 数据转换
    transform = transforms.Compose([
        transforms.ToTensor()
    ])
    
    # 创建数据集
    dataset = SegmentationDataset(img_dir, img_dir, transform, size=(args.img_size, args.img_size))
    # 注意：第二个参数也是img_dir，因为SegmentationDataset需要两个目录路径作为参数，
    # 但在预测时我们只关心输入图像，不需要mask，后面会忽略掉mask
    
    # 创建数据加载器
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=True if torch.cuda.is_available() and args.gpu else False
    )
    
    # 加载模型
    print("加载模型...")
    if args.use_light_model:
        model = LightNestedUNet(in_ch=3, out_ch=1)
        print("使用轻量级UNet++模型")
    else:
        model = NestedUNet(in_ch=3, out_ch=1)
        print("使用标准UNet++模型")
    
    # 加载权重
    try:
        model.load_state_dict(torch.load(args.model_path, map_location=device))
        print(f"成功加载模型权重: {args.model_path}")
    except Exception as e:
        print(f"加载模型权重失败: {str(e)}")
        return
    
    # 将模型移至GPU并设置为评估模式
    model = model.to(device)
    model.eval()
    
    # 创建预测可视化结果目录
    if args.visualize:
        vis_dir = os.path.join(args.output_dir, 'visualizations')
        os.makedirs(vis_dir, exist_ok=True)
    
    # 开始预测
    print("开始预测...")
    with torch.no_grad():
        for batch_idx, (images, _, filenames) in enumerate(tqdm(dataloader, desc="预测中")):
            # 将图像数据移至设备
            images = images.to(device)
            
            # 模型推理
            outputs = model(images)
            
            # 处理每个批次中的图像
            for i, filename in enumerate(filenames):
                # 提取当前样本的预测结果
                pred = outputs[i].cpu().numpy()
                
                # 二值化预测掩码
                pred_mask = (pred > args.threshold).astype(np.uint8) * 255
                
                # 保存预测掩码
                output_filename = os.path.join(args.output_dir, f"{os.path.splitext(filename)[0]}_pred.png")
                cv2.imwrite(output_filename, pred_mask[0])
                
                # 可视化预测结果
                if args.visualize:
                    # 获取原始图像并转换为NumPy数组
                    orig_img = images[i].permute(1, 2, 0).cpu().numpy()
                    orig_img = (orig_img * 255).astype(np.uint8)
                    orig_img = cv2.cvtColor(orig_img, cv2.COLOR_RGB2BGR)
                    
                    # 为预测掩码着色(转为RGB)
                    pred_vis = cv2.cvtColor(pred_mask[0], cv2.COLOR_GRAY2BGR)
                    
                    # 创建半透明覆盖
                    overlay = orig_img.copy()
                    mask_rgb = np.zeros_like(overlay)
                    mask_rgb[:, :, 0] = 0      # 蓝色通道
                    mask_rgb[:, :, 1] = 0      # 绿色通道
                    mask_rgb[:, :, 2] = pred_mask[0]  # 红色通道
                    
                    # 将掩码叠加到原始图像上
                    alpha = 0.5
                    cv2.addWeighted(mask_rgb, alpha, overlay, 1-alpha, 0, overlay)
                    
                    # 水平拼接原始图像和预测结果
                    comparison = np.hstack((orig_img, pred_vis, overlay))
                    
                    # 添加标题
                    font = cv2.FONT_HERSHEY_SIMPLEX
                    title_height = 30
                    title_img = np.ones((title_height, comparison.shape[1], 3), dtype=np.uint8) * 255
                    
                    # 在标题图像上添加文本
                    text_positions = [
                        (comparison.shape[1]//6, 20, "原始图像"),
                        (comparison.shape[1]//2, 20, "预测掩码"),
                        (5*comparison.shape[1]//6, 20, "叠加结果")
                    ]
                    
                    for pos_x, pos_y, text in text_positions:
                        cv2.putText(title_img, text, (pos_x - len(text)*4, pos_y), 
                                   font, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
                    
                    # 垂直拼接标题和图像
                    final_comparison = np.vstack((title_img, comparison))
                    
                    # 保存对比图
                    vis_filename = os.path.join(vis_dir, f"vis_{os.path.splitext(filename)[0]}.png")
                    cv2.imwrite(vis_filename, final_comparison)
    
    print(f"预测完成！所有结果已保存到: {args.output_dir}")

if __name__ == "__main__":
    predict()