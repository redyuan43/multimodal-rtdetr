#!/usr/bin/env python3
"""
检查Objects365模型与您的类别的匹配情况
"""

import os
from transformers import RTDetrForObjectDetection

def test_model(model_path, model_name):
    """测试单个模型"""
    print(f"\n🔍 测试模型: {model_name}")
    print(f"模型路径: {model_path}")
    
    try:
        model = RTDetrForObjectDetection.from_pretrained(model_path)
        print(f"✅ 模型加载成功，类别数: {model.config.num_labels}")
        
        # 获取所有类别
        all_classes = model.config.id2label
        print(f"📋 前20个类别:")
        for i in range(min(20, len(all_classes))):
            print(f"  {i}: {all_classes[i]}")
        
        # 搜索匹配的类别
        matches = []
        for target_class in target_classes:
            target_lower = target_class.lower()
            found = False
            
            for idx, pretrained_class in all_classes.items():
                pretrained_lower = pretrained_class.lower()
                
                # 完全匹配
                if target_lower == pretrained_lower:
                    matches.append((target_class, pretrained_class, idx, "完全匹配"))
                    found = True
                    break
                # 包含匹配
                elif target_lower in pretrained_lower or pretrained_lower in target_lower:
                    matches.append((target_class, pretrained_class, idx, "部分匹配"))
                    found = True
                    break
            
            if not found:
                print(f"  ❌ {target_class}: 无匹配")
        
        # 显示匹配结果
        print(f"✅ 找到的匹配:")
        for target, pretrained, idx, match_type in matches:
            print(f"  {target} -> {pretrained} (ID: {idx}, {match_type})")
        
        match_ratio = len(matches) / len(target_classes) * 100
        print(f"📊 匹配度: {match_ratio:.1f}% ({len(matches)}/{len(target_classes)})")
        
        if match_ratio >= 80:
            print("🎉 匹配度很高！建议使用此模型")
        elif match_ratio >= 50:
            print("🟡 匹配度中等，可以考虑使用")
        else:
            print("❌ 匹配度较低")
            
        return match_ratio, len(matches)
        
    except Exception as e:
        print(f"❌ 模型加载失败: {e}")
        return 0, 0

def main():
    # 您的目标类别
    global target_classes
    target_classes = [
        'box', 'phone', 'plastic bottle', 'basketball', 'book', 'trash can', 'stapler', 
        'bucket', 'chair', 'basin', 'carton', 'cigarette', 'tape', 'bottle cap', 'sack', 
        'umbrella(closed)', 'umbrella(open)', 'paper ball', 'foam paper', 'plastic bag'
    ]
    
    print("🎯 您的目标类别:")
    for i, cls in enumerate(target_classes):
        print(f"  {i}: {cls}")
    
    # 定义要测试的模型
    models_to_test = [
        {
            'path': '~/.cache/huggingface/hub/models--PekingU--rtdetr_r50vd/snapshots/df939e661d8c52e80608d1ec566561aabd25a4e7',
            'name': 'RT-DETR R50VD (Objects365)'
        },
        {
            'path': '~/.cache/huggingface/hub/models--PekingU--rtdetr_r50vd_coco_o365/snapshots/457857cec8ac28ddede40ecee9eed2beca321af8',
            'name': 'RT-DETR R50VD (COCO+Objects365)'
        }
    ]
    
    results = []
    
    for model_info in models_to_test:
        model_path = os.path.expanduser(model_info['path'])
        match_ratio, match_count = test_model(model_path, model_info['name'])
        results.append({
            'name': model_info['name'],
            'match_ratio': match_ratio,
            'match_count': match_count
        })
    
    # 总结结果
    print(f"\n📊 测试总结:")
    print("=" * 60)
    for result in results:
        print(f"{result['name']}: {result['match_ratio']:.1f}% ({result['match_count']}/{len(target_classes)})")
    
    # 推荐最佳模型
    best_model = max(results, key=lambda x: x['match_ratio'])
    print(f"\n🏆 推荐模型: {best_model['name']} (匹配度: {best_model['match_ratio']:.1f}%)")

if __name__ == "__main__":
    main() 