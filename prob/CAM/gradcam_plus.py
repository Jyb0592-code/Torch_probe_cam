import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_grad_cam_plus_plus(model: nn.Module, input_image: torch.Tensor, target_class: int) -> np.ndarray:
    model.eval()
    if torch.cuda.is_available():
        model.cuda()
        input_image = input_image.cuda()

    input_image.requires_grad_(True)
    output = model(input_image)

    grad_output = torch.zeros_like(output)
    grad_output[:, target_class] = 1
    output.backward(gradient=grad_output, retain_graph=True)

    gradients = model.gradients
    feature_map = model.feature_map

    # Compute alpha coefficients
    grads_power_2 = gradients ** 2
    grads_power_3 = grads_power_2 * gradients
    sum_activations = torch.sum(feature_map, dim=(2, 3), keepdim=True)
    eps = 1e-9
    alpha = grads_power_2 / (2 * grads_power_2 + sum_activations * grads_power_3 + eps)
    alpha = torch.where(gradients != 0, alpha, torch.tensor(0.0, device=gradients.device))

    # Compute weights
    weights = torch.maximum(gradients, torch.tensor(0.0, device=gradients.device)) * alpha
    weights = torch.sum(weights, dim=(2, 3), keepdim=True)

    # Compute Grad-CAM++ map
    cam = torch.sum(weights * feature_map, dim=1, keepdim=True)
    cam = F.relu(cam)

    # Normalize between 0 and 1
    cam = (cam - cam.min()) / (cam.max() - cam.min() + eps)
    cam = F.interpolate(cam, size=(input_image.shape[2], input_image.shape[3]), mode='bilinear', align_corners=False)
    cam = cam.detach().cpu().numpy().squeeze()

    # Normalize the image for displaying
    cam = cv2.normalize(cam, None, 0, 255, norm_type=cv2.NORM_MINMAX)
    gradcam_plus_plus = np.uint8(cam)

    return gradcam_plus_plus


def get_gradcam_plus_binary(gradcam: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    # Convert the heatmap to grayscale if it is not already (should be single-channel)
    if len(gradcam.shape) == 3:  # If the input is RGB, convert to grayscale
        gradcam = cv2.cvtColor(gradcam, cv2.COLOR_RGB2GRAY)

    # Normalize the heatmap to range [0, 255]
    gradcam_normalized = cv2.normalize(gradcam, None, 0, 255, norm_type=cv2.NORM_MINMAX)

    # Apply binary thresholding
    _, binary_image = cv2.threshold(gradcam_normalized, threshold * 255, 255, cv2.THRESH_BINARY)

    return binary_image
