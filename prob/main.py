import random
import cv2
import numpy as np
import torch
import torch.nn as nn
import os

from CAM.DeepLift import apply_deeplift, Grad_binary_heatmap
from CAM.IntegratedGradients import IntegratedGradients

from CAM.scorecam import get_score_cam,get_scorecam_binary
from Fuse.double_fuse import double_intersection, double_union, double_binarize_intersection, \
    double_binarize_union
from Fuse.fivefold_fuse import quintuple_union, quintuple_intersection, quintuple_binarize_intersection, \
    quintuple_binarize_union
from Fuse.quadruple_fuse import quadruple_intersection, quadruple_binarize_intersection, quadruple_union, \
    quadruple_binarize_union
from Fuse.triple_fuse import triple_intersection, triple_binarize_intersection, triple_binarize_union, triple_union

from methods.grad import generate_grad, generate_guided_grad, generate_rectified_grad
from methods.guided_cam import generate_guided_layercam, generate_guided_fullcam
from methods.rectgrad_cam import generate_rectified_layercam, generate_rectified_fullcam
from metrics.metric import compute_iou_and_print, compute_pa, compute_dice, compute_background_iou_and_print



def get_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')





def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # 如果使用多GPU
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 多级信任阈值
# 定义信任级别阈值
M_thresholds = {
    'low': 25,    # 将对应于数值 1
    'medium': 50, # 将对应于数值 2
    'high': 75    # 将对应于数值 3
}

# 应用阈值并创建多级别标记
def apply_thresholds(heatmap, M_thresholds):
    labels = np.zeros(heatmap.shape, dtype=int)  # 初始化标记数组为整数型
    levels = {key: idx + 1 for idx, key in enumerate(sorted(M_thresholds, key=M_thresholds.get))}
    for key, percentile in M_thresholds.items():
        threshold = np.percentile(heatmap, percentile)
        labels[heatmap >= threshold] = levels[key]
    return labels



def main(config):
    # 固定随机种子

    device = get_device()

    train_loader = get_data_loader(config.image_dir, config.mask_dir, config.batch_size, train=True)
    val_loader = get_data_loader(config.image_dir, config.mask_dir, config.batch_size, train=False)

    model = CrackClassifier(pretrained=True).to(device)
    # print_model_layers(model, "Crack Classifier Model Layers")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)

    model_path = "crack_classifier_model.pth"

    if os.path.exists(model_path):
        # 加载已训练的模型权重
        model.load_state_dict(torch.load(model_path))
        print("Loaded pre-trained model.")
    else:
        # 训练模型并保存权重
        train_model(model, criterion, optimizer, train_loader, val_loader, config.num_epochs)
        torch.save(model.state_dict(), model_path)
        print("Model trained and saved.")




    results_dir = 'CAM-results'
    iou_results_dir = 'IoU-results'
    iou_file = os.path.join(iou_results_dir, 'iou_results.txt')

    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    if not os.path.exists(iou_results_dir):
        os.makedirs(iou_results_dir)

    model.eval()

    with open(iou_file, 'w') as f:
        f.write(
            'Image\t   Gradcam_IoU    Layercam_IoU   '
            'Fullcam_IoU      '
            'grad_iou       G_Grad_IoU       R_Grad_IoU    '
            'Grad_Back_IoU   G_Back_Grad_IoU   R_Back_Grad_IoU    '
            'Full_DeepLift_grad_union_iou     Full_DeepLift_grad_union_back_iou     '
            'DeepLift_Deep_S_grad_inter_iou     DeepLift_Deep_S_grad_inter_back_iou     '
            'pix_g_Layer_iou     pix_g_Layer_back_iou     '
            'W_g_g_plus_score_iou     W_g_g_plus_score_back_iou     '
            'W_g_g_plus_Rele_iou     W_g_g_plus_Rele_back_iou     '
            'W_Deep_S_Full_iou     W_Deep_S_Full_back_iou     '
            'W_Deep_Full_grad_iou     W_Deep_Full_grad_back_iou     '
            'W_Deep_Deep_S_grad_iou     W_Deep_Deep_S_grad_back_iou     '
            'W_ig_Full_Deep_Deep_S_iou     W_ig_Full_Deep_Deep_S_back_iou     '
            'W_ig_Full_Deep_grad_iou     W_ig_Full_Deep_grad_back_iou     '
            'W_Deep_Full_Deep_S_grad_iou     W_Deep_Full_Deep_S_grad_back_iou     '
            'W_ig_Full_Deep_Deep_S_grad_iou     W_ig_Full_Deep_Deep_S_grad_back_iou     \n')



    for idx, (images, labels, masks, mask_names) in enumerate(val_loader):
        images = images.to(device)
        labels = labels.to(device)
        masks = masks.to(device)

        outputs = model(images)
        if len(outputs.size()) == 4:
            outputs = torch.nn.functional.adaptive_avg_pool2d(outputs, (1, 1)).view(outputs.size(0), -1)
        predicted_classes = torch.argmax(outputs, dim=1)

        for i in range(labels.size(0)):
            if labels[i] == -100:
                continue
            if predicted_classes[i] >= 0 and predicted_classes[i] < 2:
                predicted_class = predicted_classes[i].item()
                try:

                    input_image_standard = images[i:i + 1].clone().to(device)

                    model.zero_grad()
                    grad, grad_binary = generate_grad(model, input_image_standard, predicted_class)
                    grad_binary = apply_morphology(grad_binary)
                    grad = cv2.cvtColor(grad, cv2.COLOR_GRAY2BGR)


                    model.zero_grad()
                    guided_grad, guided_grad_binary = generate_guided_grad(model, input_image_guided, predicted_class)
                    guided_grad_binary = apply_morphology(guided_grad_binary)

                    model.zero_grad()
                    rectified_grad, rectified_grad_binary = generate_rectified_grad(model, input_image_rectified,
                                                                                    predicted_class,
                                                                                    threshold_rect=config.threshold)
                    rectified_grad_binary = apply_morphology(rectified_grad_binary)
                    model.zero_grad()



                    # GradCAM++ 方法
                    gradcam_plus_plus = get_grad_cam_plus_plus(model, input_image_standard, predicted_class)
                    gradcam_plus_plus_binary = get_gradcam_plus_binary(gradcam_plus_plus)
                    gradcam_plus_plus = np.squeeze(np.array(gradcam_plus_plus))  # 确保没有多余维度，转换为 NumPy 数组
                    gradcam_plus_plus = np.uint8(gradcam_plus_plus)  # 确保数据类型为 uint8


                    # ScoreCAM 方法
                    ScoreCAM_target_layer = model.base_model.features[-1]
                    scorecam = get_score_cam(model, input_image_standard, predicted_class, ScoreCAM_target_layer)
                    scorecam_binary = get_scorecam_binary(scorecam)



                    # DeepLift 方法
                    deeplift_heatmap = apply_deeplift(model, input_image_standard, target_class)
                    # 生成二值化热图
                    deeplift_binary = Grad_binary_heatmap(deeplift_heatmap)


                    # DeepLift Shap 方法
                    # 生成多个基线样本，例如全零，全一，随机噪声
                    baseline_zeros = torch.zeros_like(input_image_standard)
                    baseline_ones = torch.ones_like(input_image_standard)
                    baseline_noise = torch.randn_like(input_image_standard)
                    # 将多个基线样本堆叠在一起
                    baselines = torch.cat([baseline_zeros, baseline_ones, baseline_noise],
                                          dim=0)  # baselines.shape = [3, C, H, W]
                    deeplift_shap_heatmap = apply_deeplift_shap(model, input_image_standard, target_class=0, baselines=baselines,
                                                                colormap=cv2.COLORMAP_HOT)

                    deeplift_shap_binary = get_deeplift_shap_binary_heatmap(deeplift_shap_heatmap)




                    Gradcam_G_plus_Layer_inter_heat = triple_intersection(gradcam, gradcam_plus_plus, layercam_fusion)
                    Gradcam_G_plus_Layer_union_heat = triple_union(gradcam, gradcam_plus_plus, layercam_fusion)
                    # 对交集和并集进行二值化处理
                    Gradcam_G_plus_Layer_binary_inter = triple_binarize_intersection(Gradcam_G_plus_Layer_inter_heat)
                    Gradcam_G_plus_Layer_binary_union = triple_binarize_union(Gradcam_G_plus_Layer_union_heat)



                    # Gradcam ++ 、 ScoreCAM 、 RelevanceCAM   LayerCAM 的并集和交集
                    Layer_G_plus_Score_Rele_inter_heat = quadruple_intersection(layercam_fusion, gradcam_plus_plus, scorecam,
                                                                                  Rele_heatmap)
                    Layer_G_plus_Score_Rele_union_heat = quadruple_union(layercam_fusion, gradcam_plus_plus, scorecam,
                                                                           Rele_heatmap)
                    # 对交集和并集结果进行二值化
                    Layer_G_plus_Score_Rele_binary_inter = quadruple_binarize_intersection(
                        Layer_G_plus_Score_Rele_inter_heat)
                    Layer_G_plus_Score_Rele_binary_union = quadruple_binarize_union(
                        Layer_G_plus_Score_Rele_union_heat)


                    Gradcam_G_plus_Score_Rele_Layer_binary_inter = quintuple_binarize_intersection(
                        Gradcam_G_plus_Score_Rele_Layer_inter_heat)
                    Gradcam_G_plus_Score_Rele_Layer_binary_union = quintuple_binarize_union(
                        Gradcam_G_plus_Score_Rele_Layer_union_heat)




                    # DeepLift 、DeepLift Shap 的 并集和交集
                    DeepLift_Deep_S_inter_heatmap = double_intersection(deeplift_shap_heatmap, deeplift_heatmap)
                    DeepLift_Deep_S_union_heatmap = double_union(deeplift_shap_heatmap, deeplift_heatmap)
                    # 生成二值化图像
                    DeepLift_Deep_S_inter_binary = Grad_binary_heatmap(
                        DeepLift_Deep_S_inter_heatmap)
                    DeepLift_Deep_S_union_binary = Grad_binary_heatmap(DeepLift_Deep_S_union_heatmap)


                    # DeepLift 、Gradients 的 并集和交集
                    DeepLift_grad_inter_heatmap = double_intersection(grad, deeplift_heatmap)
                    DeepLift_grad_union_heatmap = double_union(grad, deeplift_heatmap)
                    # 生成二值化图像
                    DeepLift_grad_inter_binary = Grad_binary_heatmap(
                        DeepLift_grad_inter_heatmap)
                    DeepLift_grad_union_binary = Grad_binary_heatmap(DeepLift_grad_union_heatmap)


                    # DeepLift Shap 、Gradients 的 并集和交集
                    Deep_S_grad_inter_heatmap = double_intersection(grad, deeplift_shap_heatmap)
                    Deep_S_grad_union_heatmap = double_union(grad, deeplift_shap_heatmap)
                    # 生成二值化图像
                    Deep_S_grad_inter_binary = Grad_binary_heatmap(
                        Deep_S_grad_inter_heatmap)
                    Deep_S_grad_union_binary = Grad_binary_heatmap(Deep_S_grad_union_heatmap)



                    # DeepLift 、DeepLift Shap 、Gradients 的 并集和交集
                    DeepLift_Deep_S_grad_inter_heatmap = triple_intersection(deeplift_shap_heatmap, deeplift_heatmap, grad)
                    DeepLift_Deep_S_grad_union_heatmap = triple_union(deeplift_shap_heatmap, deeplift_heatmap, grad)
                    # 生成二值化图像
                    DeepLift_Deep_S_grad_inter_binary = Grad_binary_heatmap(
                        DeepLift_Deep_S_grad_inter_heatmap)
                    DeepLift_Deep_S_grad_union_binary = Grad_binary_heatmap(DeepLift_Deep_S_grad_union_heatmap)






                    pix_gradcam_threshold = np.percentile(gradcam, 75)  # 使用75百分位数作为阈值
                    pix_gradcam_plus_threshold = np.percentile(gradcam_plus_plus, 75)
                    pix_gradcam_binary = (gradcam >= pix_gradcam_threshold).astype(int)
                    pix_gradcam_plus_binary = (scorecam >= pix_gradcam_plus_threshold).astype(int)
                    pix_g_g_plus_heatmap = np.bitwise_and(pix_gradcam_binary, pix_gradcam_plus_binary)
                    pix_g_g_plus_heatmap_binary =binarize_image(pix_g_g_plus_heatmap)

                    pix_scorecam_threshold = np.percentile(scorecam, 75)
                    # 应用阈值，生成二值化热图
                    pix_scorecam_binary = (scorecam >= pix_scorecam_threshold).astype(int)
                    # 实现投票机制
                    pix_g_scorecam_heatmap = np.bitwise_and(pix_gradcam_binary, pix_scorecam_binary)
                    pix_g_scorecam_heatmap_binary = binarize_image(pix_g_scorecam_heatmap)



                    # gradcam++ scorecam RelevanceCAM
                    # 实现投票机制
                    pix_g_plus_scorecam_Rele_heatmap = np.bitwise_and(pix_g_plus_scorecam_heatmap_binary, pix_Rele_binary)
                    pix_g_plus_scorecam_Rele_heatmap_binary = binarize_image(pix_g_plus_scorecam_Rele_heatmap)

                    # gradcam++ scorecam LayerCAM
                    # 实现投票机制
                    pix_g_plus_scorecam_Layer_heatmap = np.bitwise_and(pix_g_plus_scorecam_heatmap_binary,
                                                                      pix_Layer_binary)
                    pix_g_plus_scorecam_Layer_heatmap_binary = binarize_image(pix_g_plus_scorecam_Layer_heatmap)

                    # scorecam  RelevanceCAM  LayerCAM
                    # 实现投票机制
                    pix_scorecam_Rele_Layer_heatmap = np.bitwise_and(pix_scorecam_Rele_heatmap, pix_Layer_binary)
                    pix_scorecam_Rele_Layer_heatmap_binary = binarize_image(pix_scorecam_Rele_Layer_heatmap)



                    # IntegratedGradients  Deeplift Shap
                    pix_Deep_S_threshold = np.percentile(deeplift_shap_heatmap, 75)
                    # 应用阈值，生成二值化热图
                    pix_Deep_S_binary = (deeplift_shap_heatmap >= pix_Deep_S_threshold).astype(int)
                    # 实现投票机制
                    pix_ig_Deep_S_heatmap = np.bitwise_and(pix_ig_binary, pix_Deep_S_binary)
                    pix_ig_Deep_S_heatmap_binary = grad_binarize_image(pix_ig_Deep_S_heatmap)

                    # IntegratedGradients  Gradients
                    pix_grad_threshold = np.percentile(grad, 75)
                    # 应用阈值，生成二值化热图
                    pix_grad_binary = (grad >= pix_grad_threshold).astype(int)
                    # 实现投票机制
                    pix_ig_grad_heatmap = np.bitwise_and(pix_ig_binary, pix_grad_binary)
                    pix_ig_grad_heatmap_binary = grad_binarize_image(pix_ig_grad_heatmap)

                    # DeepLift  DeepLift Shap
                    pix_Deep_Deep_S_heatmap = np.bitwise_and(pix_Deep_binary, pix_Deep_S_binary)
                    pix_Deep_Deep_S_heatmap_binary = grad_binarize_image(pix_Deep_Deep_S_heatmap)

                    # DeepLift  Gradients
                    pix_Deep_grad_heatmap = np.bitwise_and(pix_Deep_binary, pix_grad_binary)
                    pix_Deep_grad_heatmap_binary = grad_binarize_image(pix_Deep_grad_heatmap)

                    # DeepLift Shap  Gradients
                    pix_Deep_S_grad_heatmap = np.bitwise_and(pix_Deep_binary, pix_grad_binary)
                    pix_Deep_S_grad_heatmap_binary = grad_binarize_image(pix_Deep_S_grad_heatmap)


                    # DeepLift  DeepLift Shap  Gradients
                    pix_Deep_Deep_S_grad_heatmap = np.bitwise_and(pix_Deep_Deep_S_heatmap_binary, pix_grad_binary)
                    pix_Deep_Deep_S_grad_heatmap_binary = grad_binarize_image(pix_Deep_Deep_S_grad_heatmap)



                    gradcam_weight1 = 0.4
                    gradcam_plus_weight1 = 0.6
                    # 计算加权平均热图
                    W_g_g_plus_heatmap = gradcam * gradcam_weight1 + gradcam_plus_plus * gradcam_plus_weight1
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_g_plus_threshold = np.percentile(W_g_g_plus_heatmap, 80)
                    W_g_g_plus_heatmap_binary = (W_g_g_plus_heatmap >= W_g_g_plus_threshold).astype(int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_g_plus_heatmap = W_g_g_plus_heatmap * W_g_g_plus_heatmap_binary
                    W_g_g_plus_heatmap_binary =binarize_image(W_g_g_plus_heatmap)


                    gradcam_weight2 = 0.4
                    scorecam_weight2 = 0.6
                    # 计算加权平均热图
                    W_g_scorecam_heatmap = gradcam * gradcam_weight2 + scorecam * scorecam_weight2
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_scorecam_threshold = np.percentile(W_g_scorecam_heatmap, 80)
                    W_g_scorecam_heatmap_binary = (W_g_scorecam_heatmap >= W_g_scorecam_threshold).astype(int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_scorecam_heatmap = W_g_scorecam_heatmap * W_g_scorecam_heatmap_binary
                    W_g_scorecam_heatmap_binary = binarize_image(W_g_scorecam_heatmap)



                    # gradcam  LayerCAM
                    gradcam_weight4 = 0.6
                    Layer_weight4 = 0.4
                    # 计算加权平均热图
                    W_g_Layer_heatmap = gradcam * gradcam_weight4 + layercam_fusion * Layer_weight4
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_Layer_threshold = np.percentile(W_g_Layer_heatmap, 80)
                    W_g_Layer_heatmap_binary = (W_g_Layer_heatmap >= W_g_Layer_threshold).astype(int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_Layer_heatmap = W_g_Layer_heatmap * W_g_Layer_heatmap_binary
                    W_g_Layer_heatmap_binary = binarize_image(W_g_Layer_heatmap)

                    # gradcam++  scorecam
                    scorecam_weight5 = 0.7
                    gradcam_plus_weight5 = 0.3
                    # 计算加权平均热图
                    W_g_plus_score_heatmap = scorecam * scorecam_weight5 + gradcam_plus_plus * gradcam_plus_weight5
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_plus_score_threshold = np.percentile(W_g_plus_score_heatmap, 80)
                    W_g_plus_score_heatmap_binary = (W_g_plus_score_heatmap >= W_g_plus_score_threshold).astype(int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_plus_score_heatmap = W_g_plus_score_heatmap * W_g_plus_score_heatmap_binary
                    W_g_plus_score_heatmap_binary = binarize_image(W_g_plus_score_heatmap)



                    Rele_weight8 = 0.3
                    score_weight8 = 0.7
                    # 计算加权平均热图
                    W_score_Rele_heatmap = scorecam * score_weight8 + Rele_heatmap * Rele_weight8
                    # 可以选择应用阈值以确定最终的激活区域
                    W_score_Rele_threshold = np.percentile(W_score_Rele_heatmap, 80)
                    W_score_Rele_heatmap_binary = (W_score_Rele_heatmap >= W_score_Rele_threshold).astype(int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_score_Rele_heatmap = W_score_Rele_heatmap * W_score_Rele_heatmap_binary
                    W_score_Rele_heatmap_binary = binarize_image(W_score_Rele_heatmap)


                    Layer_weight10 = 0.7
                    Rele_weight10 = 0.3
                    # 计算加权平均热图
                    W_Rele_Layer_heatmap = Rele_heatmap * Rele_weight10 + layercam_fusion * Layer_weight10
                    # 可以选择应用阈值以确定最终的激活区域
                    W_Rele_Layer_threshold = np.percentile(W_Rele_Layer_heatmap, 80)
                    W_Rele_Layer_heatmap_binary = (W_Rele_Layer_heatmap >= W_Rele_Layer_threshold).astype(int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_Rele_Layer_heatmap = W_Rele_Layer_heatmap * W_Rele_Layer_heatmap_binary
                    W_Rele_Layer_heatmap_binary = binarize_image(W_Rele_Layer_heatmap)



                    # 计算加权平均热图
                    W_g_g_plus_Rele_heatmap = gradcam * gradcam_weight12 + gradcam_plus_plus * gradcam_plus_weight12 + Rele_heatmap * Rele_weight12
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_g_plus_Rele_threshold = np.percentile(W_g_g_plus_Rele_heatmap, 80)
                    W_g_g_plus_Rele_heatmap_binary = (W_g_g_plus_Rele_heatmap >= W_g_g_plus_Rele_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_g_plus_Rele_heatmap = W_g_g_plus_Rele_heatmap * W_g_g_plus_Rele_heatmap_binary
                    W_g_g_plus_Rele_heatmap_binary = binarize_image(W_g_g_plus_Rele_heatmap)

                    # 计算加权平均热图
                    W_g_g_plus_Layer_heatmap = gradcam * gradcam_weight13 + gradcam_plus_plus * gradcam_plus_weight13 + layercam_fusion * Layer_weight13
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_g_plus_Layer_threshold = np.percentile(W_g_g_plus_Layer_heatmap, 80)
                    W_g_g_plus_Layer_heatmap_binary = (W_g_g_plus_Layer_heatmap >= W_g_g_plus_Layer_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_g_plus_Layer_heatmap = W_g_g_plus_Layer_heatmap * W_g_g_plus_Layer_heatmap_binary
                    W_g_g_plus_Layer_heatmap_binary = binarize_image(W_g_g_plus_Layer_heatmap)

                    # 计算加权平均热图
                    W_g_plus_score_Rele_heatmap = Rele_heatmap * Rele_weight14 + gradcam_plus_plus * gradcam_plus_weight14 + scorecam * score_weight14
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_plus_score_Rele_threshold = np.percentile(W_g_plus_score_Rele_heatmap, 80)
                    W_g_plus_score_Rele_heatmap_binary = (W_g_plus_score_Rele_heatmap >= W_g_plus_score_Rele_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_plus_score_Rele_heatmap = W_g_plus_score_Rele_heatmap * W_g_plus_score_Rele_heatmap_binary
                    W_g_plus_score_Rele_heatmap_binary = binarize_image(W_g_plus_score_Rele_heatmap)

                    # 计算加权平均热图
                    W_g_plus_score_Layer_heatmap = layercam_fusion * Layer_weight15 + gradcam_plus_plus * gradcam_plus_weight15 + scorecam * score_weight15
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_plus_score_Layer_threshold = np.percentile(W_g_plus_score_Layer_heatmap, 80)
                    W_g_plus_score_Layer_heatmap_binary = (
                                W_g_plus_score_Layer_heatmap >= W_g_plus_score_Layer_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_plus_score_Layer_heatmap = W_g_plus_score_Layer_heatmap * W_g_plus_score_Layer_heatmap_binary

                    W_score_Rele_Layer_heatmap = Rele_heatmap * Rele_weight16 +layercam_fusion * Layer_weight16 + scorecam * score_weight16
                    # 可以选择应用阈值以确定最终的激活区域
                    W_score_Rele_Layer_threshold = np.percentile(W_score_Rele_Layer_heatmap, 80)
                    W_score_Rele_Layer_heatmap_binary = (
                                W_score_Rele_heatmap >= W_score_Rele_Layer_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_score_Rele_Layer_heatmap = W_score_Rele_Layer_heatmap * W_score_Rele_Layer_heatmap_binary

                    W_g_g_plus_score_Rele_heatmap = gradcam * gradcam_weight17 + gradcam_plus_plus * gradcam_plus_weight17 + scorecam * score_weight17 + Rele_heatmap * Rele_weight17
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_g_plus_score_Rele_threshold = np.percentile(W_g_g_plus_score_Rele_heatmap, 80)
                    W_g_g_plus_score_Rele_heatmap_binary = (W_g_g_plus_score_Rele_heatmap >= W_g_g_plus_score_Rele_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_g_plus_score_Rele_heatmap = W_g_g_plus_score_Rele_heatmap * W_g_g_plus_score_Rele_heatmap_binary

                    W_g_g_plus_score_Layer_heatmap = gradcam * gradcam_weight18 + gradcam_plus_plus * gradcam_plus_weight18 + scorecam * score_weight18 + layercam_fusion * Layer_weight18
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_g_plus_score_Layer_threshold = np.percentile(W_g_g_plus_score_Layer_heatmap, 80)
                    W_g_g_plus_score_Layer_heatmap_binary = (
                                W_g_g_plus_score_Layer_heatmap >= W_g_g_plus_score_Layer_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_g_plus_score_Layer_heatmap = W_g_g_plus_score_Layer_heatmap * W_g_g_plus_score_Layer_heatmap_binary
                    W_g_g_plus_score_Layer_heatmap_binary = binarize_image(W_g_g_plus_score_Layer_heatmap)

                    W_g_plus_score_Rele_Layer_heatmap = layercam_fusion * Layer_weight19 + gradcam_plus_plus * gradcam_plus_weight19 + scorecam * score_weight19 + Rele_heatmap * Rele_weight19
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_plus_score_Rele_Layer_threshold = np.percentile(W_g_plus_score_Rele_heatmap, 80)
                    W_g_plus_score_Rele_Layer_heatmap_binary = (
                                W_g_plus_score_Rele_Layer_heatmap >= W_g_plus_score_Rele_Layer_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_plus_score_Rele_Layer_heatmap = W_g_plus_score_Rele_Layer_heatmap * W_g_plus_score_Rele_Layer_heatmap_binary
                    W_g_plus_score_Rele_Layer_heatmap_binary = binarize_image(W_g_plus_score_Rele_Layer_heatmap)

                    W_g_g_plus_score_Rele_Layer_heatmap = gradcam * gradcam_weight20 + gradcam_plus_plus * gradcam_plus_weight20 + scorecam * score_weight20 + Rele_heatmap * Rele_weight20 + layercam_fusion * Layer_weight20
                    # 可以选择应用阈值以确定最终的激活区域
                    W_g_g_plus_score_Rele_Layer_threshold = np.percentile(W_g_g_plus_score_Rele_Layer_heatmap, 80)
                    W_g_g_plus_score_Rele_Layer_heatmap_binary = (
                                W_g_g_plus_score_Rele_Layer_heatmap >= W_g_g_plus_score_Rele_Layer_threshold).astype(
                        int)
                    # 将二值化热图转换回原始的热图强度范围
                    W_g_g_plus_score_Rele_Layer_heatmap = W_g_g_plus_score_Rele_Layer_heatmap * W_g_g_plus_score_Rele_Layer_heatmap_binary
                    W_g_g_plus_score_Rele_Layer_heatmap_binary = binarize_image(W_g_g_plus_score_Rele_Layer_heatmap)

                    W_ig_Full_heatmap = heatmap_ig * ig_weight1 + fullcam_resized * Full_weight1
                    W_ig_Full_heatmap_binary = W_binarize_image(W_ig_Full_heatmap)


                    W_ig_Deep_heatmap = (heatmap_ig * ig_weight2 + deeplift_heatmap
                                         * Deep_weight2)
                    W_ig_Deep_heatmap_binary = W_binarize_image(W_ig_Deep_heatmap)


                    W_ig_Deep_S_heatmap = heatmap_ig * ig_weight3 + deeplift_shap_heatmap * Deep_S_weight3
                    W_ig_Deep_S_heatmap = W_ig_Deep_S_heatmap
                    W_ig_Deep_S_heatmap_binary = W_binarize_image(W_ig_Deep_S_heatmap)





                    # 计算相关指标
                    mask = ensure_binary_mask(mask)
                    mask = cv2.resize(mask, (img_width, img_height))
                    mask_name = mask_names[i]
                    crack_pixels = np.sum(mask != 0)
                    total_pixels = mask.size
                    crack_ratio = crack_pixels / total_pixels
                    print(
                        f"Crack pixels in mask: {crack_pixels}, Total pixels: {total_pixels}, Crack ratio: {crack_ratio:.4f}")




                    # 计算 Relevance-CAM 的 IOU 和背景 IOU
                    rele_iou = compute_iou_and_print(Rele_binary, mask, "Relevance-CAM")
                    rele_back_iou = compute_background_iou_and_print(Rele_binary, mask, "Relevance-CAM")


                    # 计算 IntegratedGradients 的 IOU 和背景 IOU
                    ig_iou = compute_iou_and_print(ig_binary, mask, "IntegratedGradients")
                    ig_back_iou = compute_background_iou_and_print(ig_binary, mask, "IntegratedGradients")


                    # 计算 Deeplift 的 IOU 和背景 IOU
                    deeplift_iou = compute_iou_and_print(deeplift_binary, mask, "Deeplift")
                    deeplift_back_iou = compute_background_iou_and_print(deeplift_binary, mask, "Deeplift")


                    # 计算 Deeplift Shap 的 IOU 和背景 IOU
                    deeplift_shap_iou = compute_iou_and_print(deeplift_shap_binary, mask, "Deeplift")
                    deeplift_shap_back_iou = compute_background_iou_and_print(deeplift_shap_binary, mask, "Deeplift")



                    with open(iou_file, 'a') as f:
                        f.write(
                            f'Image_{idx}_{i}\t\t{gradcam_iou:.4f}\t\t\t{layercam_iou:.4f}\t\t\t'
              
                            f'{W_ig_Full_Deep_Deep_S_grad_iou:.4f}\t\t\t\t{W_ig_Full_Deep_Deep_S_grad_back_iou:.4f}\t\t\t\t\n')



                    # 保存最终图像
                    final_image = process_and_fuse_cams(input_image_standard, gradcam, gradcam_binary,

                                                        )


                    result_image_path = os.path.join(results_dir, f'Image_{idx}_{i}_CAM_results.png')
                    cv2.imwrite(result_image_path, final_image)
                    print(f"Saved final image to {result_image_path}")

                except Exception as e:
                    print(f"An error occurred: {e}")
            else:
                print(f"Skipping image {i}, predicted class {predicted_classes[i].item()} is out of range.")


if __name__ == '__main__':
    config = parse_args()
    main(config)
