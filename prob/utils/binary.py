import cv2
import numpy as np


def binarize_image(image, threshold=0.5):
    """
    二值化函数
    参数:
    image : numpy.ndarray
        输入图像数组，可以是任何形式的灰度图。
    threshold : float
        二值化阈值，大于此值的像素将设置为1，否则设置为0。

    返回:
    binary_image : numpy.ndarray
        二值化后的图像数组。
    """
    binary_image = np.where(image > threshold, 1, 0)
    return binary_image


def grad_binarize_image(heatmap, threshold=128):
    # 打印出输入图像的最小和最大像素值以检查范围
    heatmap = (heatmap * 255).astype(np.uint8)

    # 确保输入图像是uint8类型，如果不是就进行转换
    if heatmap.dtype != np.uint8:
        heatmap = cv2.convertScaleAbs(heatmap)  # 将图像转换为8位无符号整数类型

    # 检查是否为灰度图，如果不是就转换为灰度图
    if len(heatmap.shape) == 3:
        gray_image = cv2.cvtColor(heatmap, cv2.COLOR_BGR2GRAY)
    else:
        gray_image = heatmap

    # 使用cv2.threshold函数进行二值化处理
    _, binary_image = cv2.threshold(gray_image, threshold, 255, cv2.THRESH_BINARY)

    return binary_image


