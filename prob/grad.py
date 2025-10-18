import numpy as np
from matplotlib import pyplot as plt
import cv2
import tqdm

from methods.guided_backprop import replace_relu_with_guided_backprop, restore_original_relu
from methods.rectgrad import replace_relu_with_rectified_relu
from metrics.metric import compute_iou_and_print


def find_best_threshold(model, dataset, target_class, thresholds):
    best_threshold = None
    best_iou = 0.0
    ious = []

    print("Finding best threshold...")
    for threshold in tqdm.tqdm(thresholds, desc="Thresholds"):
        iou_scores = []
        for input_image, true_mask in tqdm.tqdm(dataset, desc=f"Threshold {threshold:.2f}", leave=False):
            _, gradients_binary = generate_rectified_grad(model, input_image, target_class, threshold)
            iou = compute_iou_and_print(gradients_binary, true_mask, "Rectified Gradient")
            iou_scores.append(iou)

        mean_iou = np.mean(iou_scores)
        ious.append(mean_iou)
        if mean_iou > best_iou:
            best_iou = mean_iou
            best_threshold = threshold

    print(f"Best threshold found: {best_threshold} with mean IoU: {best_iou:.4f}")
    return best_threshold, ious


def binarize_gradients(gradients, threshold=0.1):  # 修改默认阈值为0.1
    gradients_binary = (gradients > threshold * 255).astype(np.uint8) * 255
    return gradients_binary


# def apply_morphology(gradient_binary, kernel_size, dilate_iter, erode_iter):
#     # 定义一个kernel_size x kernel_size的结构元素
#     kernel = np.ones((kernel_size, kernel_size), np.uint8)
#
#     # 膨胀操作
#     dilated = cv2.dilate(gradient_binary, kernel, iterations=dilate_iter)
#
#     # 腐蚀操作
#     eroded = cv2.erode(dilated, kernel, iterations=erode_iter)
#
#     return eroded


def generate_grad(model, input_image, target_class, threshold=0.1):  # 添加阈值参数
    model.eval()
    model.zero_grad()
    input_image.requires_grad = True
    output = model(input_image)
    loss = output[0, target_class]
    loss.backward()
    gradients = input_image.grad.data[0].cpu().numpy()

    gradients = np.abs(gradients)
    gradients = np.max(gradients, axis=0)
    gradients = (gradients - np.min(gradients)) / (np.max(gradients) - np.min(gradients))
    gradients = (gradients * 255).astype(np.uint8)

    gradients_binary = binarize_gradients(gradients, threshold)
    # gradients_binary = apply_morphology(gradients_binary, kernel_size=1, dilate_iter=5, erode_iter=3)
    return gradients, gradients_binary



