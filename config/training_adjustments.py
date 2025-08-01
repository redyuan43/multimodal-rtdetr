"""
训练调整配置 - 针对第11个epoch的过拟合问题
"""

class TrainingAdjustments:
    """训练调整配置"""
    
    # 学习率调整
    REDUCED_LR = 5e-5  # 降低学习率到当前的一半
    LR_PATIENCE = 3    # ReduceLROnPlateau的patience
    LR_FACTOR = 0.5    # 学习率衰减因子
    
    # 正则化增强
    WEIGHT_DECAY = 2e-4  # 增加权重衰减
    DROPOUT_RATE = 0.1   # 在模型中添加dropout
    
    # 数据增强
    ENHANCED_AUGMENTATION = {
        'horizontal_flip': 0.5,
        'vertical_flip': 0.2,
        'rotation': 15,  # degrees
        'brightness': 0.2,
        'contrast': 0.2,
        'saturation': 0.2,
        'hue': 0.1,
        'mixup_alpha': 0.2,  # Mixup数据增强
        'cutmix_alpha': 1.0  # CutMix数据增强
    }
    
    # 早停配置
    EARLY_STOPPING = {
        'patience': 5,
        'min_delta': 0.001,
        'monitor': 'val_loss'  # 也可以是 'val_map'
    }
    
    # 模型检查点策略
    CHECKPOINT_STRATEGY = {
        'save_top_k': 3,  # 保存最好的3个模型
        'monitor': 'val_loss',
        'mode': 'min'
    }

def get_adjusted_training_command():
    """获取调整后的训练命令"""
    return """
python train.py \\
    --data_root data_test \\
    --epochs 50 \\
    --batch_size 6 \\
    --learning_rate 5e-5 \\
    --weight_decay 2e-4 \\
    --rgb_weight 0.8 \\
    --depth_weight 0.2 \\
    --patience 5 \\
    --output_dir outputs/multimodal_rtdetr_adjusted
""" 