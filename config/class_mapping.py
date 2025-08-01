"""
类别映射配置
将用户的20个类别映射到COCO的80个类别中匹配的部分
"""

# 用户的20个类别（原始）
USER_CLASSES = [
    'box', 'phone', 'plastic bottle', 'basketball', 'book', 'trash can', 
    'stapler', 'bucket', 'chair', 'basin', 'carton', 'cigarette', 'tape', 
    'bottle cap', 'sack', 'umbrella(closed)', 'umbrella(open)', 
    'paper ball', 'foam paper', 'plastic bag'
]

# COCO的80个类别
COCO_CLASSES = [
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake',
    'chair', 'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
    'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
]

# 用户类别ID -> COCO类别ID 的映射（基于0索引）
USER_TO_COCO_MAPPING = {
    1: 67,   # phone -> cell phone
    2: 39,   # plastic bottle -> bottle  
    3: 32,   # basketball -> sports ball
    4: 73,   # book -> book
    8: 56,   # chair -> chair
    15: 25,  # umbrella(closed) -> umbrella
    16: 25,  # umbrella(open) -> umbrella
}

# 有效的用户类别（只训练这些）
VALID_USER_CLASSES = list(USER_TO_COCO_MAPPING.keys())

# 映射后的类别名称
MAPPED_CLASS_NAMES = [USER_CLASSES[i] for i in VALID_USER_CLASSES]

# 新的类别数量
NUM_MAPPED_CLASSES = len(VALID_USER_CLASSES)

print(f"📊 匹配的类别数量: {NUM_MAPPED_CLASSES}")
print(f"📋 匹配的类别: {MAPPED_CLASS_NAMES}")
print(f"🔗 映射关系: {USER_TO_COCO_MAPPING}")