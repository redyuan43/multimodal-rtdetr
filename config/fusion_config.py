"""
多模态融合配置
"""

class FusionConfig:
    """多模态融合配置类"""
    
    def __init__(self):
        # RGB和深度图像融合权重
        self.rgb_weight = 0.7      # RGB图像权重
        self.depth_weight = 0.3    # 深度图像权重
        
        # 融合方式
        self.fusion_method = "weighted_sum"  # 可选: "weighted_sum", "replace_channel", "concatenate"
        
        # 深度图像预处理
        self.depth_normalize = True        # 是否对深度图像进行归一化
        self.depth_channel_repeat = True   # 是否将单通道深度图像重复为3通道
        
        # 调试相关
        self.save_fused_images = False     # 是否保存融合后的图像用于调试
        self.fused_images_dir = "debug/fused_images"
        
    def get_fusion_weights(self):
        """获取融合权重，确保归一化"""
        total = self.rgb_weight + self.depth_weight
        return self.rgb_weight / total, self.depth_weight / total
    
    def validate(self):
        """验证配置参数"""
        assert self.rgb_weight >= 0 and self.depth_weight >= 0, "权重必须非负"
        assert self.rgb_weight + self.depth_weight > 0, "权重总和必须大于0"
        assert self.fusion_method in ["weighted_sum", "replace_channel", "concatenate"], "不支持的融合方式"
        
    def __str__(self):
        return f"FusionConfig(rgb_weight={self.rgb_weight}, depth_weight={self.depth_weight}, method={self.fusion_method})"

# 默认配置实例
default_fusion_config = FusionConfig() 