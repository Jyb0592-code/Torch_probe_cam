import cv2
import numpy as np

def ensure_binary_mask(mask):
    return (mask > 0).astype(np.uint8)

def compute_iou_and_print(pred_mask, true_mask, cam_type):
    if len(pred_mask.shape) == 3:
        pred_mask = cv2.cvtColor(pred_mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if len(true_mask.shape) == 3:
        if true_mask.shape[0] == 1:
            true_mask = true_mask.squeeze(0)
        else:
            true_mask = cv2.cvtColor(true_mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)



    if union_count == 0:
        iou_score = 0.0
    else:
        iou_score = intersection_count / union_count

    return iou_score


def compute_background_iou_and_print(pred_mask, true_mask, cam_type):
    if len(pred_mask.shape) == 3:
        pred_mask = cv2.cvtColor(pred_mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)


    if union_count == 0:
        iou_score = 0.0
    else:
        iou_score = intersection_count / union_count

    return iou_score

def compute_pa(pred_mask, true_mask):
    if len(pred_mask.shape) == 3:
        pred_mask = cv2.cvtColor(pred_mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)
    if len(true_mask.shape) == 3:
        if true_mask.shape[0] == 1:
            true_mask = true_mask.squeeze(0)
        else:
            true_mask = cv2.cvtColor(true_mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)

    correct_pixels = np.sum(pred_mask == true_mask)
    total_pixels = true_mask.size
    pa_score = correct_pixels / total_pixels
    return pa_score

def compute_dice(pred_mask, true_mask):
    if len(pred_mask.shape) == 3:
        pred_mask = cv2.cvtColor(pred_mask.astype(np.uint8), cv2.COLOR_BGR2GRAY)

    intersection = (pred_mask & true_mask).sum()
    sum_true = true_mask.sum()

    if sum_pred + sum_true == 0:
        dice_score = 1.0
    else:
        dice_score = 2. * intersection / (sum_pred + sum_true)

    return dice_score
