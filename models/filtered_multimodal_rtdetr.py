"""
过滤版多模态RT-DETR2模型实现
支持RGB+深度图像的多模态融合检测，只训练匹配的类别
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import RTDetrForObjectDetection, RTDetrImageProcessor
from typing import Optional, Dict, List, Tuple
import copy
import os
from config.fusion_config import FusionConfig
from config.class_mapping import (
    USER_TO_COCO_MAPPING, 
    VALID_USER_CLASSES, 
    MAPPED_CLASS_NAMES,
    NUM_MAPPED_CLASSES,
    COCO_CLASSES
)

class FilteredMultiModalRTDETR(nn.Module):
    """过滤版多模态RT-DETR检测器 - 只训练匹配的类别"""
    
    def __init__(self, 
                 pretrained_model_name: str = "PekingU/rtdetr_r34vd",
                 fusion_config: Optional[FusionConfig] = None):
        super().__init__()
        
        self.num_classes = NUM_MAPPED_CLASSES  # 只使用匹配的类别数
        self.fusion_config = fusion_config or FusionConfig()
        self.fusion_config.validate()
        
        print(f"🎯 训练类别数: {self.num_classes}")
        print(f"📋 训练类别: {MAPPED_CLASS_NAMES}")
        
        # 加载预训练模型 - 保持原始3通道输入
        self.base_model = RTDetrForObjectDetection.from_pretrained(pretrained_model_name)
        
        # 修改分类头以适应新的类别数
        if hasattr(self.base_model, 'class_embed'):
            original_class_embed = self.base_model.class_embed
            # class_embed是一个ModuleList，包含多个线性层
            if isinstance(original_class_embed, nn.ModuleList):
                self.class_embed = nn.ModuleList()
                for layer in original_class_embed:
                    # 创建新的分类层
                    new_layer = nn.Linear(layer.in_features, self.num_classes + 1)  # +1 for background
                    
                    # 智能权重初始化 - 使用COCO映射的权重
                    with torch.no_grad():
                        # 为匹配的类别复制对应的COCO权重
                        for new_id, original_user_id in enumerate(VALID_USER_CLASSES):
                            if original_user_id in USER_TO_COCO_MAPPING:
                                coco_id = USER_TO_COCO_MAPPING[original_user_id]
                                if coco_id < layer.out_features - 1:  # 确保COCO ID在范围内
                                    # 复制对应的COCO类别权重
                                    new_layer.weight[new_id] = layer.weight[coco_id].clone()
                                    new_layer.bias[new_id] = layer.bias[coco_id].clone()
                                    print(f"🔗 类别映射: {MAPPED_CLASS_NAMES[new_id]} -> COCO类别{coco_id}({COCO_CLASSES[coco_id]})")
                        
                        # 背景类权重设置为预训练的背景类
                        if layer.out_features > 80:  # COCO背景类
                            new_layer.weight[self.num_classes] = layer.weight[-1].clone()  # 背景类
                            new_layer.bias[self.num_classes] = layer.bias[-1].clone()
                        
                        # 对没有映射的类别使用小随机值初始化
                        for new_id in range(self.num_classes):
                            if new_id not in [i for i, _ in enumerate(VALID_USER_CLASSES)]:
                                nn.init.normal_(new_layer.weight[new_id], std=0.01)
                                nn.init.constant_(new_layer.bias[new_id], -2.0)  # 负偏置降低初始置信度
                    
                    self.class_embed.append(new_layer)
            else:
                # 如果是单一线性层
                new_layer = nn.Linear(original_class_embed.in_features, self.num_classes + 1)
                with torch.no_grad():
                    # 为匹配的类别复制对应的COCO权重
                    for new_id, original_user_id in enumerate(VALID_USER_CLASSES):
                        if original_user_id in USER_TO_COCO_MAPPING:
                            coco_id = USER_TO_COCO_MAPPING[original_user_id]
                            if coco_id < original_class_embed.out_features - 1:
                                new_layer.weight[new_id] = original_class_embed.weight[coco_id].clone()
                                new_layer.bias[new_id] = original_class_embed.bias[coco_id].clone()
                    
                    # 背景类
                    new_layer.weight[self.num_classes] = original_class_embed.weight[-1].clone()
                    new_layer.bias[self.num_classes] = original_class_embed.bias[-1].clone()
                
                self.class_embed = new_layer
        
        # 保留bbox回归头
        self.bbox_embed = self.base_model.bbox_embed
        
        # 图像处理器
        self.image_processor = RTDetrImageProcessor.from_pretrained(pretrained_model_name)
        
    def fuse_rgb_depth(self, rgb_images: torch.Tensor, depth_images: torch.Tensor) -> torch.Tensor:
        """
        RGB和深度图像加权融合
        Args:
            rgb_images: RGB图像 [B, 3, H, W]  
            depth_images: 深度图像 [B, 1, H, W] 或 [B, 3, H, W]
        Returns:
            融合后的图像 [B, 3, H, W]
        """
        # 确保深度图像是3通道（如果是1通道则重复）
        if depth_images.shape[1] == 1:
            depth_images = depth_images.repeat(1, 3, 1, 1)
        elif depth_images.shape[1] != 3:
            # 如果不是1通道也不是3通道，取前3个通道
            depth_images = depth_images[:, :3]
        
        # 获取归一化的融合权重
        rgb_weight, depth_weight = self.fusion_config.get_fusion_weights()
        
        # 加权融合
        if self.fusion_config.fusion_method == "weighted_sum":
            fused = rgb_weight * rgb_images + depth_weight * depth_images
        elif self.fusion_config.fusion_method == "replace_channel":
            fused = rgb_images.clone()
            fused[:, 2:3] = depth_images[:, 0:1]  # 用深度替换B通道
        else:  # 默认使用加权融合
            fused = rgb_weight * rgb_images + depth_weight * depth_images
            
        return fused
    
    def forward(self, 
                rgb_images: torch.Tensor, 
                depth_images: torch.Tensor,
                labels: Optional[List[Dict]] = None) -> Dict:
        """
        Args:
            rgb_images: RGB图像 [B, 3, H, W]
            depth_images: 深度图像 [B, 3, H, W]  
            labels: 训练时的标签
        Returns:
            模型输出字典
        """
        # RGB和深度图像加权融合
        fused_input = self.fuse_rgb_depth(rgb_images, depth_images)
        
        # 创建pixel_mask
        batch_size = fused_input.shape[0]
        height, width = fused_input.shape[2], fused_input.shape[3]
        pixel_mask = torch.ones(batch_size, height, width, dtype=torch.bool, device=fused_input.device)
        
        # 使用原始的3通道base_model进行前向传播
        outputs = self.base_model(
            pixel_values=fused_input,
            pixel_mask=pixel_mask,
            labels=labels
        )
        
        # 替换分类头输出
        if hasattr(outputs, 'logits'):
            # 替换为我们的分类头
            if isinstance(self.class_embed, nn.ModuleList):
                # 对于ModuleList，使用最后一个分类头
                outputs.logits = self.class_embed[-1](outputs.last_hidden_state)
            else:
                outputs.logits = self.class_embed(outputs.last_hidden_state)
        
        return outputs
    
    def predict(self, rgb_images, depth_images, threshold=0.5):
        """
        预测函数
        
        Args:
            rgb_images: RGB图像 [B, 3, H, W]
            depth_images: 深度图像 [B, 3, H, W] 
            threshold: 置信度阈值
            
        Returns:
            预测结果列表
        """
        self.eval()
        with torch.no_grad():
            # 前向传播
            outputs = self.forward(rgb_images, depth_images)
            
            predictions = []
            batch_size = rgb_images.shape[0]
            
            for i in range(batch_size):
                # 获取logits和boxes
                if hasattr(outputs, 'logits'):
                    logits = outputs.logits[i]  # [300, num_classes+1]
                    boxes = outputs.pred_boxes[i]  # [300, 4]
                elif 'logits' in outputs:
                    logits = outputs['logits'][i]
                    boxes = outputs['pred_boxes'][i]
                else:
                    print("❌ 无法找到logits输出")
                    predictions.append({
                        'boxes': torch.empty(0, 4),
                        'scores': torch.empty(0),
                        'labels': torch.empty(0, dtype=torch.long)
                    })
                    continue
                
                # 计算置信度（前景类别，排除背景）
                probs = F.softmax(logits, dim=-1)[:, :self.num_classes]  # 排除背景类
                max_probs, predicted_classes = probs.max(dim=-1)
                
                # 过滤低置信度预测
                valid_mask = max_probs > threshold
                
                if valid_mask.sum() > 0:
                    valid_boxes = boxes[valid_mask]
                    valid_scores = max_probs[valid_mask]
                    valid_labels = predicted_classes[valid_mask]
                    
                    # 转换box格式 (如果需要)
                    # RT-DETR输出的是归一化的中心点坐标格式
                    # 需要转换为绝对坐标的x1,y1,x2,y2格式
                    H, W = rgb_images.shape[2], rgb_images.shape[3]
                    
                    # 从 [cx, cy, w, h] 转换为 [x1, y1, x2, y2]
                    cx, cy, w, h = valid_boxes[:, 0], valid_boxes[:, 1], valid_boxes[:, 2], valid_boxes[:, 3]
                    x1 = (cx - w/2) * W
                    y1 = (cy - h/2) * H  
                    x2 = (cx + w/2) * W
                    y2 = (cy + h/2) * H
                    
                    valid_boxes = torch.stack([x1, y1, x2, y2], dim=1)
                    
                    predictions.append({
                        'boxes': valid_boxes,
                        'scores': valid_scores,
                        'labels': valid_labels,
                        'class_names': [MAPPED_CLASS_NAMES[idx] for idx in valid_labels.cpu().numpy()]
                    })
                else:
                    predictions.append({
                        'boxes': torch.empty(0, 4),
                        'scores': torch.empty(0),
                        'labels': torch.empty(0, dtype=torch.long),
                        'class_names': []
                    })
            
            return predictions