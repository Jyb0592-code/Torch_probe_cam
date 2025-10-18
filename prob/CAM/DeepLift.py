import cv2
import numpy as np
import torch
from captum.attr import DeepLift
from torch import nn


def apply_deeplift(model: nn.Module, input_image: torch.Tensor, target_class: int) -> np.ndarray:
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    input_image = input_image.to(device)

    # 确保输入张量需要计算梯度
    input_image.requires_grad = True

    # 如果输入没有批次维度，添加批次维度
    if input_image.dim() == 3:
        input_image = input_image.unsqueeze(0)

    # 初始化 DeepLIFT
    deeplift = DeepLift(model)

    # 计算 DeepLIFT 属性
    attributions = deeplift.attribute(input_image, target=target_class)

    # 去除批次维度并将其转换为 NumPy 数组
    attributions = attributions.squeeze().detach().cpu().numpy()

    # 检查并处理可能的多通道数据
    if attributions.ndim == 3 and attributions.shape[0] == 3:  # 假设是 RGB 三通道
        attributions = np.mean(attributions, axis=0)  # 转换为灰度图

    # 归一化属性图，使其值在 1% 到 99% 之间，去掉极端值
    attributions_min, attributions_max = np.percentile(attributions, 1), np.percentile(attributions, 99)
    attributions = np.clip(attributions, attributions_min, attributions_max)

    # 归一化到 0 到 255 范围内
    attributions = (attributions - attributions_min) / (attributions_max - attributions_min + 1e-9)
    attributions = np.uint8(255 * attributions)

    # 应用颜色映射，将灰度图像转换为彩色热图
    deeplift_heatmap = cv2.applyColorMap(attributions, cv2.COLORMAP_JET)
    # 手动反转颜色
    deeplift_heatmap = 255 - deeplift_heatmap
    return deeplift_heatmap


def Grad_binary_heatmap(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    # 二值化处理
    gray_heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)  # 先转为灰度图像
    _, binary_image = cv2.threshold(gray_heatmap, threshold * 255, 255, cv2.THRESH_BINARY)
    return binary_image
