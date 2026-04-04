import torch
from torch.optim.optimizer import Optimizer
import math
import torch.nn.functional as F

class FReSCO(Optimizer):
    r"""针对卫星图像人工林分割的优化器"""
    
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0.01, amsgrad=False):
        if not 0.0 <= lr:
            raise ValueError("Invalid learning rate: {}".format(lr))
        if not 0.0 <= eps:
            raise ValueError("Invalid epsilon value: {}".format(eps))
        if not 0.0 <= betas[0] < 1.0:
            raise ValueError("Invalid beta parameter at index 0: {}".format(betas[0]))
        if not 0.0 <= betas[1] < 1.0:
            raise ValueError("Invalid beta parameter at index 1: {}".format(betas[1]))
            
        defaults = dict(lr=lr, betas=betas, eps=eps,
                       weight_decay=weight_decay, amsgrad=amsgrad,
                       # 新增人工林分割相关参数
                       boundary_enhance=True,      # 边界增强
                       spectral_balance=True,      # 光谱平衡
                       texture_weight=1.2,         # 纹理权重
                       seasonal_adapt=True,        # 季节性适应
                       scale_factors={'small': 1.1, 'medium': 1.0, 'large': 0.9}  # 尺度因子
                       )
        super(FReSCO, self).__init__(params, defaults)
        
        # 初始化边界梯度历史
        self.boundary_buffer = {}
        # 初始化季节性特征统计
        self.seasonal_stats = {'mean': None, 'std': None}

    def __setstate__(self, state):
        super(FReSCO, self).__setstate__(state)
        for group in self.param_groups:
            group.setdefault('amsgrad', False)
            group.setdefault('boundary_enhance', True)
            group.setdefault('spectral_balance', True)
            group.setdefault('seasonal_adapt', True)

    @torch.no_grad()
    def step(self, closure=None):
        """执行参数更新步骤"""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                    
                grad = p.grad
                
                # 1. 边界增强处理
                if group['boundary_enhance'] and hasattr(p, '_boundary_mask'):
                    boundary_mask = getattr(p, '_boundary_mask')
                    if boundary_mask is not None:
                        # 根据参数维度调整边界掩码
                        if len(p.shape) == 1:  # 对于1D参数（如偏置项）
                            if len(boundary_mask.shape) == 4:
                                boundary_mask = boundary_mask.mean(dim=[0,1,2,3])
                            elif len(boundary_mask.shape) == 3:
                                boundary_mask = boundary_mask.mean(dim=[0,1,2])
                            elif len(boundary_mask.shape) == 2:
                                boundary_mask = boundary_mask.mean(dim=[0,1])
                            # 扩展到参数的形状
                            boundary_mask = boundary_mask.expand(p.shape[0])
                        
                        elif len(p.shape) == 2:  # 对于2D参数
                            if len(boundary_mask.shape) == 4:
                                # 计算空间维度的平均值
                                boundary_mask = boundary_mask.mean(dim=[2,3])  # [B, C]
                                # 确保维度匹配
                                if boundary_mask.shape != p.shape:
                                    # 如果形状不匹配，取平均值并扩展
                                    boundary_mask = boundary_mask.mean(0, keepdim=True).expand(p.shape[0], -1)
                                    if boundary_mask.shape[1] != p.shape[1]:
                                        boundary_mask = boundary_mask.mean(1, keepdim=True).expand(-1, p.shape[1])
                            
                        elif len(p.shape) == 4:  # 对于4D参数（卷积权重）
                            if len(boundary_mask.shape) == 4:
                                if boundary_mask.shape[1] != p.shape[1]:
                                    boundary_mask = boundary_mask.repeat(1, p.shape[1], 1, 1)
                                if boundary_mask.shape[0] != p.shape[0]:
                                    boundary_mask = boundary_mask[0].unsqueeze(0).repeat(p.shape[0], 1, 1, 1)
                            
                        # 确保边界掩码的形状与参数匹配
                        try:
                            assert boundary_mask.shape == p.shape, \
                                f"Boundary mask shape {boundary_mask.shape} doesn't match parameter shape {p.shape}"
                        except AssertionError:
                            # 如果形状仍然不匹配，使用广播
                            boundary_mask = torch.ones_like(p) * boundary_mask.mean()
                        
                        # 增强边界区域的梯度
                        grad = grad * (1.0 + 0.5 * boundary_mask)
                        
                        # 边界一致性约束
                        param_id = id(p)
                        if param_id not in self.boundary_buffer:
                            self.boundary_buffer[param_id] = grad.clone()
                        else:
                            # 计算与历史梯度的一致性
                            consistency = F.cosine_similarity(
                                grad.flatten(),
                                self.boundary_buffer[param_id].flatten(),
                                dim=0
                            )
                            # 根据一致性调整梯度
                            if consistency > 0.5:
                                grad = grad * 1.2  # 增强一致方向
                            else:
                                grad = grad * 0.8  # 减弱不一致方向
                            # 更新历史
                            self.boundary_buffer[param_id] = grad.clone()

                # 2. 光谱平衡处理
                if group['spectral_balance'] and hasattr(p, '_channel_type'):
                    channel_type = getattr(p, '_channel_type')
                    if channel_type == 'nir':  # 近红外通道
                        grad = grad * 1.2  # 增强植被特征
                    elif channel_type == 'red':  # 红光通道
                        grad = grad * 1.1  # 轻微增强
                
                # 3. 纹理特征增强
                if hasattr(p, '_texture_sensitive'):
                    grad = grad * group['texture_weight']
                
                # 4. 季节性适应
                if group['seasonal_adapt'] and hasattr(p, '_seasonal_features'):
                    if self.seasonal_stats['mean'] is None:
                        # 初始化季节性统计
                        self.seasonal_stats['mean'] = grad.mean()
                        self.seasonal_stats['std'] = grad.std()
                    else:
                        # 根据季节性变化调整梯度
                        normalized_grad = (grad - self.seasonal_stats['mean']) / self.seasonal_stats['std']
                        grad = grad * (1.0 + 0.1 * torch.tanh(normalized_grad))
                
                # 5. 尺度自适应
                if hasattr(p, '_forest_scale'):
                    scale = getattr(p, '_forest_scale')
                    if scale in group['scale_factors']:
                        grad = grad * group['scale_factors'][scale]

                # 原有的 Adam 更新逻辑
                if grad.is_sparse:
                    grad = grad.coalesce()
                    grad_values = grad.values()
                else:
                    grad_values = grad

                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    if group['amsgrad']:
                        state['max_exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                if group['amsgrad']:
                    max_exp_avg_sq = state['max_exp_avg_sq']
                beta1, beta2 = group['betas']

                state['step'] += 1

                if group['weight_decay'] != 0:
                    grad_values = grad_values.add(p, alpha=group['weight_decay'])

                # 更新动量
                exp_avg.mul_(beta1).add_(grad_values, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad_values, grad_values, value=1 - beta2)

                if group['amsgrad']:
                    torch.max(max_exp_avg_sq, exp_avg_sq, out=max_exp_avg_sq)
                    denom = max_exp_avg_sq.sqrt().add_(group['eps'])
                else:
                    denom = exp_avg_sq.sqrt().add_(group['eps'])

                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] * math.sqrt(bias_correction2) / bias_correction1

                p.addcdiv_(exp_avg, denom, value=-step_size)

        # 在step方法中添加学习率调整逻辑
        if hasattr(self, 'lr_schedule'):
            # 基于步数调整学习率
            for group in self.param_groups:
                group['lr'] = self.lr_schedule(state['step'])

        return loss
