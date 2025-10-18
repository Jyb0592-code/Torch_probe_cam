import numpy as np
import cv2


def triple_intersection(heatmap1: np.ndarray, heatmap2: np.ndarray, heatmap3: np.ndarray) -> np.ndarray:
    """
    计算三个热图的交集

    :param heatmap1: 第一个热图
    :param heatmap2: 第二个热图
    :param heatmap3: 第三个热图
    :return: 三个热图的交集
    """
    intersection_heatmap = np.minimum(np.minimum(heatmap1, heatmap2), heatmap3)
    return intersection_heatmap


def triple_union(heatmap1: np.ndarray, heatmap2: np.ndarray, heatmap3: np.ndarray) -> np.ndarray:
    """
    计算三个热图的并集

    :param heatmap1: 第一个热图
    :param heatmap2: 第二个热图
    :param heatmap3: 第三个热图
    :return: 三个热图的并集
    """
    union_heatmap = np.maximum(np.maximum(heatmap1, heatmap2), heatmap3)
    return union_heatmap


def triple_binarize_intersection(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    对交集结果进行二值化处理

    :param heatmap: 三个热图的交集结果
    :param threshold: 二值化的阈值，默认是0.5
    :return: 二值化后的交集结果
    """
    # 归一化热图到 [0, 255]
    heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, norm_type=cv2.NORM_MINMAX)

    # 应用二值化
    _, binary_image = cv2.threshold(heatmap_normalized, threshold * 255, 255, cv2.THRESH_BINARY)

    return binary_image


def triple_binarize_union(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    对并集结果进行二值化处理

    :param heatmap: 三个热图的并集结果
    :param threshold: 二值化的阈值，默认是0.5
    :return: 二值化后的并集结果
    """
    # 归一化热图到 [0, 255]
    heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, norm_type=cv2.NORM_MINMAX)

    # 应用二值化
    _, binary_image = cv2.threshold(heatmap_normalized, threshold * 255, 255, cv2.THRESH_BINARY)

    return binary_image