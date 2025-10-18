import numpy as np
import cv2


def quadruple_intersection(heatmap1: np.ndarray, heatmap2: np.ndarray, heatmap3: np.ndarray, heatmap4: np.ndarray) -> np.ndarray:
    """
    计算四个热图的交集

    :param heatmap1: 第一个热图
    :param heatmap2: 第二个热图
    :param heatmap3: 第三个热图
    :param heatmap4: 第四个热图
    :return: 四个热图的交集
    """
    intersection_heatmap = np.minimum(np.minimum(heatmap1, heatmap2), np.minimum(heatmap3, heatmap4))
    return intersection_heatmap


def quadruple_union(heatmap1: np.ndarray, heatmap2: np.ndarray, heatmap3: np.ndarray, heatmap4: np.ndarray) -> np.ndarray:
    """
    计算四个热图的并集

    :param heatmap1: 第一个热图
    :param heatmap2: 第二个热图
    :param heatmap3: 第三个热图
    :param heatmap4: 第四个热图
    :return: 四个热图的并集
    """
    union_heatmap = np.maximum(np.maximum(heatmap1, heatmap2), np.maximum(heatmap3, heatmap4))
    return union_heatmap


def quadruple_binarize_intersection(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    对四个热图交集的结果进行二值化操作

    :param heatmap: 交集热图
    :param threshold: 二值化阈值
    :return: 二值化后的交集热图
    """
    heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, norm_type=cv2.NORM_MINMAX)
    _, binary_image = cv2.threshold(heatmap_normalized, threshold * 255, 255, cv2.THRESH_BINARY)
    return binary_image


def quadruple_binarize_union(heatmap: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    """
    对四个热图并集的结果进行二值化操作

    :param heatmap: 并集热图
    :param threshold: 二值化阈值
    :return: 二值化后的并集热图
    """
    heatmap_normalized = cv2.normalize(heatmap, None, 0, 255, norm_type=cv2.NORM_MINMAX)
    _, binary_image = cv2.threshold(heatmap_normalized, threshold * 255, 255, cv2.THRESH_BINARY)
    return binary_image
