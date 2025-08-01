"""
多模态RT-DETR损失函数
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List
from scipy.optimize import linear_sum_assignment
import numpy as np

class HungarianMatcher(nn.Module):
    """匈牙利匹配器"""
    
    def __init__(self, cost_class: float = 1, cost_bbox: float = 1, cost_giou: float = 1):
        super().__init__()
        self.cost_class = cost_class
        self.cost_bbox = cost_bbox
        self.cost_giou = cost_giou
        
    def forward(self, outputs: Dict, targets: List[Dict]) -> List:
        """执行匈牙利匹配"""
        with torch.no_grad():
            bs, num_queries = outputs["logits"].shape[:2]
            
            # 展平所有预测
            out_prob = outputs["logits"].flatten(0, 1).softmax(-1)  # [batch_size * num_queries, num_classes]
            out_bbox = outputs["pred_boxes"].flatten(0, 1)  # [batch_size * num_queries, 4]
            
            # 合并所有目标
            tgt_ids = torch.cat([v["labels"] for v in targets])
            tgt_bbox = torch.cat([v["boxes"] for v in targets])
            
            # 计算分类成本
            cost_class = -out_prob[:, tgt_ids]
            
            # 计算L1成本
            cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
            
            # 计算GIoU成本
            cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), 
                                           box_cxcywh_to_xyxy(tgt_bbox))
            
            # 最终成本矩阵
            C = self.cost_bbox * cost_bbox + self.cost_class * cost_class + self.cost_giou * cost_giou
            C = C.view(bs, num_queries, -1).cpu()
            
            sizes = [len(v["boxes"]) for v in targets]
            indices = [linear_sum_assignment(c[i]) for i, c in enumerate(C.split(sizes, -1))]
            
            return [(torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)) 
                   for i, j in indices]

class MultiModalRTDETRLoss(nn.Module):
    """多模态RT-DETR损失函数"""
    
    def __init__(self, 
                 num_classes: int,
                 matcher_cost_class: float = 2.0,
                 matcher_cost_bbox: float = 5.0, 
                 matcher_cost_giou: float = 2.0,
                 weight_class: float = 1.0,
                 weight_bbox: float = 5.0,
                 weight_giou: float = 2.0,
                 focal_alpha: float = 0.75,
                 focal_gamma: float = 2.0):
        super().__init__()
        
        self.num_classes = num_classes
        self.weight_class = weight_class
        self.weight_bbox = weight_bbox
        self.weight_giou = weight_giou
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma
        
        # 匈牙利匹配器
        self.matcher = HungarianMatcher(
            cost_class=matcher_cost_class,
            cost_bbox=matcher_cost_bbox,
            cost_giou=matcher_cost_giou
        )
        
    def focal_loss(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Focal Loss"""
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        p_t = torch.exp(-ce_loss)
        focal_loss = self.focal_alpha * (1 - p_t) ** self.focal_gamma * ce_loss
        return focal_loss.mean()
    
    def forward(self, outputs: Dict, targets: List[Dict]) -> Dict[str, torch.Tensor]:
        """计算损失"""
        # 匈牙利匹配
        indices = self.matcher(outputs, targets)
        
        # 计算有效目标数量
        num_targets = sum(len(t["labels"]) for t in targets)
        num_targets = torch.as_tensor([num_targets], dtype=torch.float, device=next(iter(outputs.values())).device)
        
        # 分类损失
        class_loss = self.compute_class_loss(outputs, targets, indices)
        
        # 边界框损失
        bbox_loss = self.compute_bbox_loss(outputs, targets, indices, num_targets)
        
        # GIoU损失
        giou_loss = self.compute_giou_loss(outputs, targets, indices, num_targets)
        
        # 总损失
        total_loss = (self.weight_class * class_loss + 
                     self.weight_bbox * bbox_loss + 
                     self.weight_giou * giou_loss)
        
        return {
            'total_loss': total_loss,
            'class_loss': class_loss,
            'bbox_loss': bbox_loss,
            'giou_loss': giou_loss
        }
    
    def compute_class_loss(self, outputs: Dict, targets: List[Dict], indices: List) -> torch.Tensor:
        """计算分类损失"""
        logits = outputs['logits']
        
        idx = self._get_src_permutation_idx(indices)
        target_classes_o = torch.cat([t["labels"][J] for t, (_, J) in zip(targets, indices)])
        target_classes = torch.full(logits.shape[:2], self.num_classes,
                                  dtype=torch.int64, device=logits.device)
        target_classes[idx] = target_classes_o
        
        # 使用Focal Loss
        target_classes_onehot = torch.zeros([logits.shape[0], logits.shape[1], logits.shape[2] + 1],
                                          dtype=logits.dtype, layout=logits.layout, device=logits.device)
        target_classes_onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
        target_classes_onehot = target_classes_onehot[:, :, :-1]
        
        loss_ce = sigmoid_focal_loss(logits, target_classes_onehot, alpha=self.focal_alpha, gamma=self.focal_gamma)
        return loss_ce.mean()
    
    def compute_bbox_loss(self, outputs: Dict, targets: List[Dict], indices: List, num_targets: torch.Tensor) -> torch.Tensor:
        """计算边界框L1损失"""
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        
        loss_bbox = F.l1_loss(src_boxes, target_boxes, reduction='none')
        return loss_bbox.sum() / num_targets
    
    def compute_giou_loss(self, outputs: Dict, targets: List[Dict], indices: List, num_targets: torch.Tensor) -> torch.Tensor:
        """计算GIoU损失"""
        idx = self._get_src_permutation_idx(indices)
        src_boxes = outputs['pred_boxes'][idx]
        target_boxes = torch.cat([t['boxes'][i] for t, (_, i) in zip(targets, indices)], dim=0)
        
        loss_giou = 1 - torch.diag(generalized_box_iou(
            box_cxcywh_to_xyxy(src_boxes),
            box_cxcywh_to_xyxy(target_boxes)
        ))
        return loss_giou.sum() / num_targets
    
    def _get_src_permutation_idx(self, indices: List) -> tuple:
        """获取源排列索引"""
        batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
        src_idx = torch.cat([src for (src, _) in indices])
        return batch_idx, src_idx

def box_cxcywh_to_xyxy(x: torch.Tensor) -> torch.Tensor:
    """转换框格式从(cx, cy, w, h)到(x1, y1, x2, y2)"""
    x_c, y_c, w, h = x.unbind(-1)
    b = [(x_c - 0.5 * w), (y_c - 0.5 * h),
         (x_c + 0.5 * w), (y_c + 0.5 * h)]
    return torch.stack(b, dim=-1)

def box_area(boxes: torch.Tensor) -> torch.Tensor:
    """计算框面积"""
    return (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

def box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor):
    """计算IoU，返回IoU和union"""
    area1 = box_area(boxes1)
    area2 = box_area(boxes2)
    
    lt = torch.max(boxes1[:, None, :2], boxes2[:, :2])  # [N,M,2]
    rb = torch.min(boxes1[:, None, 2:], boxes2[:, 2:])  # [N,M,2]
    
    wh = (rb - lt).clamp(min=0)  # [N,M,2]
    inter = wh[:, :, 0] * wh[:, :, 1]  # [N,M]
    
    union = area1[:, None] + area2 - inter
    iou = inter / union
    return iou, union

def generalized_box_iou(boxes1: torch.Tensor, boxes2: torch.Tensor) -> torch.Tensor:
    """计算Generalized IoU"""
    iou, union = box_iou(boxes1, boxes2)
    
    lt = torch.min(boxes1[:, None, :2], boxes2[:, :2])
    rb = torch.max(boxes1[:, None, 2:], boxes2[:, 2:])
    
    wh = (rb - lt).clamp(min=0)
    area = wh[:, :, 0] * wh[:, :, 1]
    
    return iou - (area - union) / area

def sigmoid_focal_loss(inputs: torch.Tensor, targets: torch.Tensor, alpha: float = 0.75, gamma: float = 2.0) -> torch.Tensor:
    """Sigmoid Focal Loss"""
    p = torch.sigmoid(inputs)
    ce_loss = F.binary_cross_entropy_with_logits(inputs, targets, reduction="none")
    p_t = p * targets + (1 - p) * (1 - targets)
    loss = ce_loss * ((1 - p_t) ** gamma)
    
    if alpha >= 0:
        alpha_t = alpha * targets + (1 - alpha) * (1 - targets)
        loss = alpha_t * loss
    
    return loss 