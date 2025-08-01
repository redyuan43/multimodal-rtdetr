"""
可视化工具
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import List, Dict, Optional
import torch

def visualize_predictions(rgb_image: np.ndarray,
                         depth_image: np.ndarray,
                         predictions: Dict,
                         targets: Optional[Dict] = None,
                         class_names: List[str] = None,
                         save_path: Optional[str] = None,
                         threshold: float = 0.5) -> np.ndarray:
    """
    可视化RGB-深度图像和检测结果
    
    Args:
        rgb_image: RGB图像 [H, W, 3]
        depth_image: 深度图像 [H, W]
        predictions: 预测结果字典
        targets: 真实标注（可选）
        class_names: 类别名称列表
        save_path: 保存路径（可选）
        threshold: 置信度阈值
    
    Returns:
        可视化图像
    """
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # 显示RGB图像和预测
    axes[0].imshow(rgb_image)
    axes[0].set_title('RGB Image with Predictions')
    axes[0].axis('off')
    
    # 显示深度图像和预测
    axes[1].imshow(depth_image, cmap='viridis')
    axes[1].set_title('Depth Image with Predictions')
    axes[1].axis('off')
    
    # 绘制预测框
    if predictions and len(predictions['boxes']) > 0:
        draw_boxes(axes[0], predictions, class_names, threshold, color='red', label_prefix='Pred: ')
        draw_boxes(axes[1], predictions, class_names, threshold, color='red', label_prefix='Pred: ')
    
    # 绘制真实框
    if targets and len(targets['boxes']) > 0:
        draw_boxes(axes[0], targets, class_names, 0.0, color='green', label_prefix='GT: ')
        draw_boxes(axes[1], targets, class_names, 0.0, color='green', label_prefix='GT: ')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"保存可视化结果到: {save_path}")
    
    # 转换为numpy数组
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    plt.close(fig)
    return img_array

def draw_boxes(ax, annotations: Dict, class_names: List[str], threshold: float, 
               color: str = 'red', label_prefix: str = ''):
    """
    在图像上绘制边界框
    """
    boxes = annotations['boxes']
    labels = annotations['labels']
    scores = annotations.get('scores', None)
    
    for i in range(len(boxes)):
        # 检查置信度阈值
        if scores is not None and scores[i] < threshold:
            continue
            
        box = boxes[i]
        label = labels[i]
        
        # 转换框格式 (YOLO格式 -> 图像坐标)
        if isinstance(box, torch.Tensor):
            box = box.cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.cpu().item()
            
        # YOLO格式 [center_x, center_y, width, height] -> [x1, y1, width, height]
        img_height, img_width = ax.get_images()[0].get_array().shape[:2]
        
        cx, cy, w, h = box
        x1 = (cx - w/2) * img_width
        y1 = (cy - h/2) * img_height
        width = w * img_width
        height = h * img_height
        
        # 创建矩形框
        rect = patches.Rectangle((x1, y1), width, height, 
                               linewidth=2, edgecolor=color, facecolor='none')
        ax.add_patch(rect)
        
        # 添加标签
        class_name = class_names[label] if class_names and label < len(class_names) else f'Class_{label}'
        if scores is not None:
            label_text = f'{label_prefix}{class_name}: {scores[i]:.2f}'
        else:
            label_text = f'{label_prefix}{class_name}'
            
        ax.text(x1, y1-5, label_text, color=color, fontsize=10, 
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.7))

def create_comparison_grid(images: List[np.ndarray], 
                          titles: List[str],
                          save_path: Optional[str] = None) -> np.ndarray:
    """
    创建图像对比网格
    """
    n_images = len(images)
    n_cols = min(4, n_images)
    n_rows = (n_images + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5*n_cols, 4*n_rows))
    if n_rows == 1 and n_cols == 1:
        axes = [axes]
    elif n_rows == 1 or n_cols == 1:
        axes = axes.flatten()
    else:
        axes = axes.flatten()
    
    for i, (img, title) in enumerate(zip(images, titles)):
        axes[i].imshow(img)
        axes[i].set_title(title)
        axes[i].axis('off')
    
    # 隐藏多余的子图
    for i in range(n_images, len(axes)):
        axes[i].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
    
    # 转换为numpy数组
    fig.canvas.draw()
    img_array = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    img_array = img_array.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    
    plt.close(fig)
    return img_array

def plot_training_curves(train_losses: List[float], 
                        val_losses: List[float],
                        metrics_history: List[Dict[str, float]],
                        save_path: Optional[str] = None):
    """
    绘制训练曲线
    """
    epochs = range(1, len(train_losses) + 1)
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # 损失曲线
    axes[0, 0].plot(epochs, train_losses, 'b-', label='Training Loss')
    axes[0, 0].plot(epochs, val_losses, 'r-', label='Validation Loss')
    axes[0, 0].set_title('Training and Validation Loss')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    if metrics_history:
        # mAP曲线
        map_values = [m['mAP'] for m in metrics_history]
        axes[0, 1].plot(epochs, map_values, 'g-', label='mAP')
        axes[0, 1].set_title('Mean Average Precision')
        axes[0, 1].set_xlabel('Epoch')
        axes[0, 1].set_ylabel('mAP')
        axes[0, 1].legend()
        axes[0, 1].grid(True)
        
        # 精度和召回率
        precision_values = [m['precision'] for m in metrics_history]
        recall_values = [m['recall'] for m in metrics_history]
        axes[1, 0].plot(epochs, precision_values, 'b-', label='Precision')
        axes[1, 0].plot(epochs, recall_values, 'r-', label='Recall')
        axes[1, 0].set_title('Precision and Recall')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Score')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
        
        # mAP@0.5和mAP@0.75
        map50_values = [m['mAP50'] for m in metrics_history]
        map75_values = [m['mAP75'] for m in metrics_history]
        axes[1, 1].plot(epochs, map50_values, 'g-', label='mAP@0.5')
        axes[1, 1].plot(epochs, map75_values, 'orange', label='mAP@0.75')
        axes[1, 1].set_title('mAP at Different IoU Thresholds')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('mAP')
        axes[1, 1].legend()
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=150)
        print(f"保存训练曲线到: {save_path}")
    
    plt.show()

def denormalize_image(tensor: torch.Tensor, mean: List[float] = [0.485, 0.456, 0.406], 
                     std: List[float] = [0.229, 0.224, 0.225]) -> np.ndarray:
    """
    反归一化图像张量
    """
    if isinstance(tensor, torch.Tensor):
        tensor = tensor.cpu()
        
    # 反归一化
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    
    # 转换为numpy并调整维度
    img = tensor.numpy()
    if img.ndim == 3:
        img = np.transpose(img, (1, 2, 0))
    
    # 限制在[0, 1]范围内
    img = np.clip(img, 0, 1)
    
    # 转换为0-255范围
    img = (img * 255).astype(np.uint8)
    
    return img 