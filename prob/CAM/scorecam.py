import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

def get_score_cam(model: nn.Module, input_image: torch.Tensor, target_class: int, target_layer) -> np.ndarray:
    model.eval()

    if torch.cuda.is_available():
        model.cuda()
        input_image = input_image.cuda()

    # Capture feature maps using forward hook
    feature_map = None

    def forward_hook(module, input, output):
        nonlocal feature_map
        feature_map = output.detach()

    # Register the hook
    hook = target_layer.register_forward_hook(forward_hook)

    # Forward pass through the model
    with torch.no_grad():
        _ = model(input_image)

    hook.remove()  # Remove hook after capturing feature map

    # Check if the feature map was correctly captured
    if feature_map is None:
        raise RuntimeError("Feature map was not captured properly. Ensure that the target layer is correct.")

    # Upsample the feature maps to match the input image size
    upsample = torch.nn.Upsample(size=(input_image.shape[2], input_image.shape[3]), mode='bilinear',
                                 align_corners=False)
    upsampled_feature_maps = upsample(feature_map)

    # Normalize the feature maps
    upsampled_feature_maps = upsampled_feature_maps - upsampled_feature_maps.min(dim=-1, keepdim=True)[0]
    upsampled_feature_maps = upsampled_feature_maps / (upsampled_feature_maps.max(dim=-1, keepdim=True)[0] + 1e-8)

    # Multiply the input image with each feature map, then pass through the model to get the score for the target class
    score_weights = []
    for i in range(upsampled_feature_maps.shape[1]):
        weighted_input = input_image * upsampled_feature_maps[:, i:i + 1, :, :]
        output = model(weighted_input)
        score_weights.append(output[0, target_class].item())

    score_weights = torch.tensor(score_weights).to(input_image.device)
    score_weights = F.softmax(score_weights, dim=0)  # Normalize weights with softmax

    # Weighted sum of the feature maps
    scorecam = torch.zeros(feature_map.shape[2:], dtype=torch.float32).to(input_image.device)
    for i, weight in enumerate(score_weights):
        scorecam += weight * feature_map[0, i, :, :]

    scorecam = F.relu(scorecam)

    # Normalize CAM between 0 and 1
    scorecam = (scorecam - scorecam.min()) / (scorecam.max() - scorecam.min() + 1e-9)
    scorecam = scorecam.cpu().numpy()  # Convert to NumPy array

    # Resize CAM to match the input image size
    scorecam = cv2.resize(scorecam, (input_image.shape[3], input_image.shape[2]))

    # Ensure cam is single-channel grayscale
    if scorecam.ndim == 3 and scorecam.shape[2] == 3:
        scorecam = cv2.cvtColor(scorecam, cv2.COLOR_BGR2GRAY)

    # Normalize CAM to [0, 255] and convert to uint8
    scorecam = np.uint8(255 * scorecam)

    return scorecam

def get_scorecam_binary(scorecam: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    # Convert the heatmap to grayscale if it is not already (should be single-channel)
    if len(scorecam.shape) == 3:  # If the input is RGB, convert to grayscale
        scorecam = cv2.cvtColor(scorecam, cv2.COLOR_RGB2GRAY)

    # Normalize the heatmap to range [0, 255]
    scorecam_normalized = cv2.normalize(scorecam, None, 0, 255, norm_type=cv2.NORM_MINMAX)

    # Apply binary thresholding
    _, binary_image = cv2.threshold(scorecam_normalized, threshold * 255, 255, cv2.THRESH_BINARY)

    return binary_image