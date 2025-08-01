# 多模态RT-DETR2：RGB+深度图像融合目标检测

基于RT-DETR2模型实现的可见光和深度图像多模态融合目标检测系统。

## 🚀 项目特色

- **多模态融合**：同时利用RGB和深度信息进行目标检测
- **先进架构**：基于RT-DETR2的端到端检测器，无需NMS后处理
- **高效训练**：支持预训练模型微调，加速收敛
- **完整工具链**：包含训练、推理、可视化等完整工具

## 📊 数据集信息

- **类别数量**：20个日常物品类别
- **数据格式**：RGB图像 + 深度图像 + YOLO格式标注
- **类别列表**：
  ```
  box, phone, plastic bottle, basketball, book, trash can, 
  stapler, bucket, chair, basin, carton, cigarette, tape, 
  bottle cap, sack, umbrella(closed), umbrella(open), 
  paper ball, foam paper, plastic bag
  ```

## 🏗️ 模型架构

### 预训练模型选择
- **推荐模型**：`PekingU/rtdetr_r50vd_coco_o365`
- **性能指标**：mAP 55.3%, FPS 108 (T4 GPU)
- **参数量**：42M
- **优势**：在Objects365数据集预训练，覆盖大量日常物品

### 多模态融合策略
1. **双流骨干网络**：RGB和深度图像分别使用ResNet-50提取特征
2. **注意力融合**：多尺度特征的交叉注意力机制融合
3. **统一编码器**：融合后的特征通过RT-DETR编码器处理
4. **端到端检测**：直接输出目标类别和边界框，无需NMS

## 📦 环境配置

### 依赖安装
```bash
pip install -r requirements.txt
```

### 主要依赖
- PyTorch >= 2.0.0
- transformers >= 4.20.0
- opencv-python >= 4.6.0
- albumentations
- matplotlib
- tensorboard

## 🔧 使用方法

### 1. 数据准备
确保数据集按以下结构组织：
```
data_test/
├── images/
│   ├── rgb/          # RGB图像
│   └── depth/        # 深度图像
└── labels/
    ├── labels_rgb/   # RGB标注文件
    ├── labels_depth/ # 深度标注文件
    └── labels_depth/classes.txt  # 类别文件
```

### 2. 测试数据加载器
```bash
Bash(python3 -c "
      from config.class_mapping import *
      print('📊 匹配分析结果:')
      print(f'🎯 训练类别数: {NUM_MAPPED_CLASSES}')
      print(f'📋 训练类别: {MAPPED_CLASS_NAMES}')
      print(f'🔗 映射关系:')
      for user_id, coco_id in USER_TO_COCO_MAPPING.items():
          user_name = USER_CLASSES[user_id]
          coco_name = COCO_CLASSES[coco_id]
          print(f'  {user_name} (ID:{user_id}) -> {coco_name} (COCO ID:{coco_id})')
      ")
  ⎿  📊 匹配的类别数量: 7
     📋 匹配的类别: ['phone', 'plastic bottle', 'basketball', 'book', 'chair', 'umbrella(closed)', 'umbrella(open)']
     🔗 映射关系: {1: 67, 2: 39, 3: 32, 4: 73, 8: 56, 15: 25, 16: 25}
     📊 匹配分析结果:
     🎯 训练类别数: 7
     📋 训练类别: ['phone', 'plastic bottle', 'basketball', 'book', 'chair', 'umbrella(closed)', 'umbrella(open)']
     🔗 映射关系:
       phone (ID:1) -> cell phone (COCO ID:67)
       plastic bottle (ID:2) -> bottle (COCO ID:39)
       basketball (ID:3) -> sports ball (COCO ID:32)
       book (ID:4) -> book (COCO ID:73)
       chair (ID:8) -> chair (COCO ID:56)
       umbrella(closed) (ID:15) -> umbrella (COCO ID:25)
       umbrella(open) (ID:16) -> umbrella (COCO ID:25)
```

### 3. 模型训练
```bash
python3 train_filtered.py \
      --data_root data_test \
      --epochs 50 \
      --batch_size 4 \
      --learning_rate 1e-4 \
      --output_dir outputs/filtered_multimodal_rtdetr
```

#### 训练参数说明
- `--data_root`: 数据集根目录
- `--num_classes`: 类别数量
- `--epochs`: 训练轮数
- `--batch_size`: 批大小
- `--learning_rate`: 学习率
- `--pretrained_model`: 预训练模型名称
- `--output_dir`: 输出目录

### 4. 模型推理

#### 单张图像推理
```bash
python inference.py \
    --model_path outputs/multimodal_rtdetr/best.pth \
    --mode single \
    --rgb_path path/to/rgb_image.png \
    --depth_path path/to/depth_image.png \
    --threshold 0.5
```

#### 数据集批量推理
```bash
python inference.py \
    --model_path outputs/multimodal_rtdetr/best.pth \
    --mode dataset \
    --data_root data_test \
    --threshold 0.5 \
    --output_dir inference_results
```

## 📁 项目结构

```
rt-detr2/
├── data/
│   └── dataset.py              # 多模态数据加载器
├── models/
│   └── multimodal_rtdetr.py    # 多模态RT-DETR模型
├── utils/
│   ├── loss.py                 # 损失函数
│   ├── metrics.py              # 评估指标
│   └── visualization.py       # 可视化工具
├── train.py                    # 训练脚本
├── inference.py                # 推理脚本
├── test_data_loader.py         # 数据加载器测试
├── requirements.txt            # 依赖列表
├── model_selection.md          # 模型选择说明
└── README.md                   # 项目说明
```

## 🎯 性能指标

### 训练监控
- 支持TensorBoard实时监控
- 自动保存最佳模型
- 损失曲线和评估指标可视化

### 评估指标
- mAP (Mean Average Precision)
- mAP@0.5, mAP@0.75
- 精度和召回率
- 每类别AP统计

## 📈 训练技巧

1. **学习率调度**：使用CosineAnnealingLR
2. **数据增强**：随机翻转、亮度对比度调整、几何变换
3. **梯度裁剪**：防止梯度爆炸
4. **损失函数**：Focal Loss + L1 Loss + GIoU Loss
5. **多尺度训练**：输入图像640x640

## 🔍 多模态融合细节

### 特征融合方式
1. **注意力融合**：自注意力 + 交叉注意力
2. **通道注意力**：SE模块风格的通道重要性学习
3. **空间注意力**：空间位置重要性权重
4. **简单拼接**：基线方法

### 融合策略优势
- 充分利用RGB和深度的互补信息
- 注意力机制自适应权重分配
- 多尺度特征融合提升检测精度

## 📊 实验结果

### 数据集统计
- 训练样本：约80张图像对
- 验证样本：约20张图像对
- 平均每张图像检测目标：1-3个

### 性能预期
- 基于预训练模型微调，预期在验证集上达到较高的检测精度
- 多模态融合相比单模态预期提升5-10% mAP

## 🛠️ 开发说明

### 扩展功能
1. **新增类别**：修改`classes.txt`和`num_classes`参数
2. **不同融合策略**：在`MultiModalFusion`中添加新方法
3. **其他骨干网络**：替换ResNet为其他架构

### 调试技巧
1. 使用`test_data_loader.py`验证数据加载
2. 检查TensorBoard监控训练过程
3. 使用小批量数据快速验证模型

## 🤝 贡献指南

1. Fork本仓库
2. 创建功能分支
3. 提交更改
4. 发起Pull Request

## 📄 许可证

本项目遵循Apache 2.0许可证。

## 🙏 致谢

- RT-DETR团队提供的优秀预训练模型
- HuggingFace Transformers库的强大支持
- 数据集贡献者的辛勤工作

---

## 🚀 快速开始

1. **克隆仓库**
   ```bash
   git clone <your-repo-url>
   cd rt-detr2
   ```

2. **安装依赖**
   ```bash
   pip install -r requirements.txt
   ```

3. **测试数据加载**
   ```bash
   python3 test_data_loader.py
   ```

4. **开始训练**
   ```bash
   python3 train.py --data_root data_test --epochs 50
   ```

5. **模型推理**
   ```bash
   python3 inference.py --model_path outputs/multimodal_rtdetr/best.pth --mode dataset
   ```

**祝您使用愉快！** 🎉 