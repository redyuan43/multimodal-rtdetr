# RT-DETR预训练模型选择

## 数据集分析
- **类别数量**: 20个日常物品类别
- **具体类别**: box, phone, plastic bottle, basketball, book, trash can, stapler, bucket, chair, basin, carton, cigarette, tape, bottle cap, sack, umbrella(closed), umbrella(open), paper ball, foam paper, plastic bag
- **数据特点**: 生活日常用品，与COCO和Objects365数据集有良好重叠

## 推荐预训练模型
**选择**: `PekingU/rtdetr_r50vd_coco_o365`

### 选择理由:
1. **覆盖面广**: 在Objects365（365个类别）上预训练，覆盖大量日常物品
2. **性能优秀**: 达到55.3% AP，性能表现良好  
3. **模型规模适中**: ResNet-50作为backbone，平衡精度和速度
4. **类别匹配度高**: 用户的20个类别都是日常物品，与预训练数据重叠度高
5. **官方支持**: 来自北京大学，有完整的HuggingFace支持

### 模型性能指标:
- **AP**: 55.3% (Objects365 pretrained)
- **Parameters**: 42M
- **FPS**: 108 (T4 GPU)
- **输入尺寸**: 640x640

### 替代选择:
- `PekingU/rtdetr_r101vd_coco_o365` - 更高精度(56.2% AP)但速度较慢(74 FPS)
- `PekingU/rtdetr_r18vd` - 更快速度(217 FPS)但精度较低(46.5% AP)

## 实现:
1. 基于此预训练模型设计多模态融合架构
2. 支持RGB+深度图像输入
3. 适配20个类别的输出头 