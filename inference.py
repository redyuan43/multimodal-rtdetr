"""
多模态RT-DETR2推理脚本
"""

import os
import torch
import cv2
import numpy as np
import argparse
from pathlib import Path
import json
from PIL import Image
import matplotlib.pyplot as plt

from models.multimodal_rtdetr import MultiModalRTDETR
from data.dataset import MultiModalDataset
from utils.visualization import visualize_predictions, denormalize_image
import albumentations as A
from albumentations.pytorch import ToTensorV2

class MultiModalInference:
    """多模态推理器"""
    
    def __init__(self, 
                 model_path: str,
                 num_classes: int = 20,
                 device: str = 'auto',
                 img_size: int = 640):
        """
        Args:
            model_path: 模型权重路径
            num_classes: 类别数量
            device: 设备('cuda', 'cpu', 'auto')
            img_size: 输入图像大小
        """
        self.num_classes = num_classes
        self.img_size = img_size
        
        # 设备选择
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"🔥 使用设备: {self.device}")
        
        # 加载模型
        self.model = self.load_model(model_path)
        
        # 设置数据变换
        self.setup_transforms()
        
        # 加载类别名称
        self.class_names = self.load_class_names()
        
        print(f"✅ 推理器初始化完成")
        print(f"📊 类别数量: {self.num_classes}")
        print(f"🏷️ 类别名称: {self.class_names}")
    
    def load_model(self, model_path: str) -> MultiModalRTDETR:
        """加载训练好的模型"""
        print(f"📂 加载模型: {model_path}")
        
        # 创建模型
        model = MultiModalRTDETR(num_classes=self.num_classes)
        model.to(self.device)
        
        # 加载权重
        if os.path.exists(model_path):
            checkpoint = torch.load(model_path, map_location=self.device)
            
            # 如果是完整的检查点，提取模型状态
            if 'model_state_dict' in checkpoint:
                model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ 加载检查点 (epoch: {checkpoint.get('epoch', 'unknown')})")
            else:
                model.load_state_dict(checkpoint)
                print(f"✅ 加载模型权重")
        else:
            print(f"⚠️ 模型文件不存在，使用预训练权重: {model_path}")
        
        model.eval()
        return model
    
    def setup_transforms(self):
        """设置图像变换"""
        self.rgb_transform = A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2()
        ])
        
        self.depth_transform = A.Compose([
            A.Resize(self.img_size, self.img_size),
            A.Normalize(mean=[0.5], std=[0.5]),
            ToTensorV2()
        ])
    
    def load_class_names(self) -> list:
        """加载类别名称"""
        try:
            # 尝试从数据集加载
            classes_file = "data_test/labels/labels_depth/classes.txt"
            if os.path.exists(classes_file):
                with open(classes_file, 'r', encoding='utf-8') as f:
                    classes = [line.strip() for line in f.readlines() if line.strip()]
                return classes
        except:
            pass
        
        # 默认类别名称
        return [f'class_{i}' for i in range(self.num_classes)]
    
    def preprocess_images(self, rgb_path: str, depth_path: str):
        """预处理图像对"""
        # 加载RGB图像
        rgb_image = cv2.imread(rgb_path)
        if rgb_image is None:
            raise ValueError(f"无法加载RGB图像: {rgb_path}")
        rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_BGR2RGB)
        
        # 加载深度图像
        depth_image = cv2.imread(depth_path, cv2.IMREAD_GRAYSCALE)
        if depth_image is None:
            raise ValueError(f"无法加载深度图像: {depth_path}")
        
        # 保存原始图像用于可视化
        original_rgb = rgb_image.copy()
        original_depth = depth_image.copy()
        
        # 应用变换
        rgb_transformed = self.rgb_transform(image=rgb_image)['image']
        depth_transformed = self.depth_transform(image=depth_image)['image']
        
        # 确保深度图像是单通道
        if depth_transformed.dim() == 3 and depth_transformed.shape[0] == 3:
            depth_transformed = depth_transformed[0:1]
        elif depth_transformed.dim() == 2:
            depth_transformed = depth_transformed.unsqueeze(0)
        
        # 添加批次维度
        rgb_tensor = rgb_transformed.unsqueeze(0).to(self.device)
        depth_tensor = depth_transformed.unsqueeze(0).to(self.device)
        
        return rgb_tensor, depth_tensor, original_rgb, original_depth
    
    def predict_single(self, 
                      rgb_path: str, 
                      depth_path: str, 
                      threshold: float = 0.5,
                      save_path: str = None) -> dict:
        """
        单张图像推理
        
        Args:
            rgb_path: RGB图像路径
            depth_path: 深度图像路径
            threshold: 置信度阈值
            save_path: 结果保存路径
            
        Returns:
            预测结果字典
        """
        print(f"🔍 推理图像对:")
        print(f"  RGB: {rgb_path}")
        print(f"  Depth: {depth_path}")
        
        # 预处理
        rgb_tensor, depth_tensor, original_rgb, original_depth = self.preprocess_images(rgb_path, depth_path)
        
        # 推理
        with torch.no_grad():
            predictions = self.model.predict(rgb_tensor, depth_tensor, threshold=threshold)
        
        result = predictions[0]  # 取第一张图像的结果
        
        # 转换结果为CPU
        for key in result:
            if isinstance(result[key], torch.Tensor):
                result[key] = result[key].cpu()
        
        print(f"🎯 检测到 {len(result['boxes'])} 个目标")
        
        # 打印检测结果
        for i in range(len(result['boxes'])):
            class_id = result['labels'][i].item()
            score = result['scores'][i].item()
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}'
            print(f"  - {class_name}: {score:.3f}")
        
        # 可视化结果
        if save_path:
            vis_img = visualize_predictions(
                original_rgb, 
                original_depth,
                result,
                class_names=self.class_names,
                save_path=save_path,
                threshold=threshold
            )
            print(f"💾 保存可视化结果: {save_path}")
        
        return result
    
    def predict_batch(self, 
                     image_pairs: list,
                     threshold: float = 0.5,
                     output_dir: str = "inference_results") -> list:
        """
        批量推理
        
        Args:
            image_pairs: [(rgb_path, depth_path), ...] 图像对列表
            threshold: 置信度阈值
            output_dir: 输出目录
            
        Returns:
            预测结果列表
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        results = []
        
        for i, (rgb_path, depth_path) in enumerate(image_pairs):
            print(f"\n📸 处理第 {i+1}/{len(image_pairs)} 张图像对")
            
            try:
                save_path = os.path.join(output_dir, f"result_{i:04d}.png")
                result = self.predict_single(rgb_path, depth_path, threshold, save_path)
                
                # 添加额外信息
                result['rgb_path'] = rgb_path
                result['depth_path'] = depth_path
                result['save_path'] = save_path
                
                results.append(result)
                
            except Exception as e:
                print(f"❌ 处理失败: {e}")
                continue
        
        # 保存汇总结果
        summary_path = os.path.join(output_dir, "summary.json")
        self.save_results_summary(results, summary_path)
        
        return results
    
    def predict_dataset(self, 
                       data_root: str = "data_test",
                       threshold: float = 0.5,
                       output_dir: str = "inference_results") -> list:
        """
        对整个数据集进行推理
        """
        print(f"📂 加载数据集: {data_root}")
        
        # 创建数据集（不使用数据增强）
        dataset = MultiModalDataset(data_root, mode='val', img_size=self.img_size, augment=False)
        
        image_pairs = []
        for i in range(len(dataset.image_pairs)):
            pair = dataset.image_pairs[i]
            image_pairs.append((pair['rgb_path'], pair['depth_path']))
        
        print(f"📊 找到 {len(image_pairs)} 对图像")
        
        return self.predict_batch(image_pairs, threshold, output_dir)
    
    def save_results_summary(self, results: list, save_path: str):
        """保存结果汇总"""
        summary = {
            'total_images': len(results),
            'total_detections': sum(len(r['boxes']) for r in results),
            'class_statistics': {},
            'results': []
        }
        
        # 统计每个类别的检测数量
        class_counts = {}
        for result in results:
            for label in result['labels']:
                class_id = label.item()
                class_name = self.class_names[class_id] if class_id < len(self.class_names) else f'class_{class_id}'
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        summary['class_statistics'] = class_counts
        
        # 添加每张图像的结果概要
        for i, result in enumerate(results):
            result_summary = {
                'image_id': i,
                'rgb_path': result.get('rgb_path', ''),
                'depth_path': result.get('depth_path', ''),
                'num_detections': len(result['boxes']),
                'detected_classes': [self.class_names[label.item()] if label.item() < len(self.class_names) 
                                   else f'class_{label.item()}' for label in result['labels']]
            }
            summary['results'].append(result_summary)
        
        # 保存JSON
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        print(f"📊 结果汇总:")
        print(f"  总图像数: {summary['total_images']}")
        print(f"  总检测数: {summary['total_detections']}")
        print(f"  类别统计: {summary['class_statistics']}")
        print(f"💾 保存汇总到: {save_path}")

def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description='多模态RT-DETR推理')
    
    # 模型相关
    parser.add_argument('--model_path', type=str, required=True,
                        help='模型权重路径')
    parser.add_argument('--num_classes', type=int, default=20,
                        help='类别数量')
    parser.add_argument('--img_size', type=int, default=640,
                        help='输入图像大小')
    parser.add_argument('--device', type=str, default='auto',
                        choices=['auto', 'cuda', 'cpu'],
                        help='推理设备')
    
    # 输入相关
    parser.add_argument('--mode', type=str, default='dataset',
                        choices=['single', 'batch', 'dataset'],
                        help='推理模式')
    parser.add_argument('--rgb_path', type=str,
                        help='RGB图像路径 (single模式)')
    parser.add_argument('--depth_path', type=str,
                        help='深度图像路径 (single模式)')
    parser.add_argument('--data_root', type=str, default='data_test',
                        help='数据集根目录 (dataset模式)')
    parser.add_argument('--image_list', type=str,
                        help='图像对列表文件 (batch模式)')
    
    # 输出相关
    parser.add_argument('--output_dir', type=str, default='inference_results',
                        help='输出目录')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='置信度阈值')
    
    return parser.parse_args()

def main():
    """主函数"""
    args = parse_args()
    
    print("🚀 开始多模态RT-DETR推理...")
    print(f"🎯 模型路径: {args.model_path}")
    print(f"🎯 推理模式: {args.mode}")
    print(f"🎯 置信度阈值: {args.threshold}")
    
    # 创建推理器
    inferencer = MultiModalInference(
        model_path=args.model_path,
        num_classes=args.num_classes,
        device=args.device,
        img_size=args.img_size
    )
    
    # 根据模式执行推理
    if args.mode == 'single':
        if not args.rgb_path or not args.depth_path:
            raise ValueError("single模式需要指定rgb_path和depth_path")
        
        save_path = os.path.join(args.output_dir, "single_result.png")
        os.makedirs(args.output_dir, exist_ok=True)
        
        result = inferencer.predict_single(
            args.rgb_path, 
            args.depth_path, 
            args.threshold,
            save_path
        )
        
    elif args.mode == 'batch':
        if not args.image_list:
            raise ValueError("batch模式需要指定image_list文件")
        
        # 读取图像对列表
        image_pairs = []
        with open(args.image_list, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) == 2:
                    image_pairs.append((parts[0], parts[1]))
        
        results = inferencer.predict_batch(
            image_pairs,
            args.threshold,
            args.output_dir
        )
        
    elif args.mode == 'dataset':
        results = inferencer.predict_dataset(
            args.data_root,
            args.threshold,
            args.output_dir
        )
    
    print(f"\n🎉 推理完成! 结果保存在: {args.output_dir}")

if __name__ == '__main__':
    main() 