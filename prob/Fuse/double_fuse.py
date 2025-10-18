import numpy as np
import cv2


def double_intersection(heatmap_gradcam: np.ndarray, heatmap_gradcam_plus_plus: np.ndarray) -> np.ndarray:
    """
    计算 Grad-CAM 和 Grad-CAM++ 热图的交集

    :param heatmap_gradcam: Grad-CAM 生成的热图
    :param heatmap_gradcam_plus_plus: Grad-CAM++ 生成的热图
    :return: 交集热图
    """
    intersection_heatmap = np.minimum(heatmap_gradcam, heatmap_gradcam_plus_plus)
    return intersection_heatmap


def double_union(heatmap_gradcam: np.ndarray, heatmap_gradcam_plus_plus: np.ndarray) -> np.ndarray:
    """
    计算 Grad-CAM 和 Grad-CAM++ 热图的并集

    :param heatmap_gradcam: Grad-CAM 生成的热图
    :param heatmap_gradcam_plus_plus: Grad-CAM++ 生成的热图
    :return: 并集热图
    """
    union_heatmap = np.maximum(heatmap_gradcam, heatmap_gradcam_plus_plus)
    return union_heatmap


import cv2
import numpy as np

def double_binarize_intersection(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    # 归一化热图到 [0, 255]
    heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, norm_type=cv2.NORM_MINMAX)

    # 应用二值化
    _, binary_image = cv2.threshold(heatmap_normalized, threshold * 255, 255, cv2.THRESH_BINARY)

    # 将二值图像的值从 [0, 255] 转换为 [0, 1]
    binary_image = binary_image.astype(np.float32) / 255.0

    return binary_image

def double_binarize_union(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    # 归一化热图到 [0, 255]
    heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, norm_type=cv2.NORM_MINMAX)

    # 应用二值化
    _, binary_image = cv2.threshold(heatmap_normalized, threshold * 255, 255, cv2.THRESH_BINARY)

    # 将二值图像的值从 [0, 255] 转换为 [0, 1]
    binary_image = binary_image.astype(np.float32) / 255.0

    return binary_image