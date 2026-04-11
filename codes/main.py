"""
V21: Focal Loss + Weight Grid Search
快速搜索最佳权重组合

测试权重组合：
1. (0.3, 0.7) - 更重视Risk
2. (0.4, 0.6) - 您建议的
3. (0.45, 0.55) - 微调
4. (0.5, 0.5) - V20的baseline

目标：找到Binary和Risk都优秀的平衡点
时间：每个组合30分钟，共2小时
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm import tqdm

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from v3 import ToMRiskDataset, collate_fn, evaluate, set_seed
from v9 import ToMRiskDetectorV9
from v20 import FocalLoss

# ==================== 配置 ====================
# Paths, backbone, and hyperparameters all come from config.py.
# Override any of them by editing config.py or setting TOMGUARD_* env vars.
from config import (
    TRAIN_PATH,
    TEST_PATH,
    OUTPUT_DIR as BASE_OUTPUT_DIR,
    BASE_MODEL,
    BATCH_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    DEVICE,
    SEED,
)
'''
# 权重组合
WEIGHT_CONFIGS = [
    {'alpha': 0.3, 'beta': 0.7, 'name': 'risk_focused'},
    {'alpha': 0.4, 'beta': 0.6, 'name': 'risk_preferred'},
    {'alpha': 0.45, 'beta': 0.55, 'name': 'slight_risk'},
    {'alpha': 0.5, 'beta': 0.5, 'name': 'balanced_v20'},
]
'''
WEIGHT_CONFIGS = [
    {'alpha': 0.4, 'beta': 0.6, 'name': 'risk_preferred'},
]

def train_with_weights(alpha, beta, config_name, train_loader, test_loader, device, tokenizer):
    """使用特定权重训练模型"""
    output_dir = f'{BASE_OUTPUT_DIR}/{config_name}_a{alpha}_b{beta}'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n{'='*80}")
    print(f"Training: {config_name}")
    print(f"Alpha (Binary): {alpha}, Beta (Risk): {beta}")
    print(f"{'='*80}")
    
    # 模型
    model = ToMRiskDetectorV9(BASE_MODEL, num_risk_levels=4).to(device)
    
    # 损失函数
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    from v3 import ImprovedCORALLoss
    risk_weights = torch.tensor([0.8, 0.9, 1.3, 2.0]).to(device)
    criterion_risk = ImprovedCORALLoss(class_weights=risk_weights, gamma=2.5)
    
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, 
                                                num_warmup_steps=int(total_steps * 0.1), 
                                                num_training_steps=total_steps)
    
    # 训练
    best_combined = 0  # Binary F1 + Risk QWK的加权和
    
    for epoch in range(NUM_EPOCHS):
        # Training
        model.train()
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}", leave=False):
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            tom_features = batch['tom_features'].to(device)
            binary_labels = batch['binary_labels'].to(device)
            risk_levels = batch['risk_levels'].to(device)
            
            binary_logits, risk_logits = model(input_ids, attention_mask, tom_features)
            
            binary_loss = focal_loss(binary_logits, binary_labels)
            
            dangerous_mask = (risk_levels != -1)
            if dangerous_mask.sum() > 0:
                risk_loss = criterion_risk(risk_logits[dangerous_mask], risk_levels[dangerous_mask])
            else:
                risk_loss = torch.tensor(0.0, device=device)
            
            # 使用当前权重
            loss = alpha * binary_loss + beta * risk_loss
            
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
        
        # 评估
        if (epoch + 1) % 5 == 0 or epoch == NUM_EPOCHS - 1:
            test_metrics = evaluate(model, test_loader, device)
            
            # 综合指标：Binary F1和Risk QWK的加权和
            combined_score = test_metrics['binary_f1'] + test_metrics['risk_qwk']
            
            print(f"Epoch {epoch+1}: Binary F1={test_metrics['binary_f1']:.4f}, "
                  f"AUROC={test_metrics['binary_auroc']:.4f}, Risk QWK={test_metrics['risk_qwk']:.4f}, "
                  f"Combined={combined_score:.4f}")
            
            if combined_score > best_combined:
                best_combined = combined_score
                torch.save({
                    'model_state_dict': model.state_dict(), 
                    'metrics': test_metrics,
                    'config': {'alpha': alpha, 'beta': beta, 'name': config_name}
                }, f'{output_dir}/best_model.pt')
    
    # 最终评估
    checkpoint = torch.load(f'{output_dir}/best_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    final_metrics = evaluate(model, test_loader, device)
    
    return final_metrics


def main():
    set_seed(SEED)
    device = torch.device(DEVICE)
    os.makedirs(BASE_OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("V21: Weight Grid Search with Focal Loss")
    print("="*80)
    print(f"测试 {len(WEIGHT_CONFIGS)} 个权重组合")
    
    # 加载数据
    with open(TRAIN_PATH, 'r') as f:
        train_data = json.load(f)
    with open(TEST_PATH, 'r') as f:
        test_data = json.load(f)
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    train_dataset = ToMRiskDataset(train_data, tokenizer)
    test_dataset = ToMRiskDataset(test_data, tokenizer)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, 
                              collate_fn=collate_fn, drop_last=True, num_workers=0)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, 
                             collate_fn=collate_fn, num_workers=0)
    
    # 搜索所有权重组合
    all_results = []
    
    for config in WEIGHT_CONFIGS:
        alpha = config['alpha']
        beta = config['beta']
        name = config['name']
        
        metrics = train_with_weights(alpha, beta, name, train_loader, test_loader, device, tokenizer)
        
        result = {
            'config': config,
            'metrics': metrics
        }
        all_results.append(result)
    
    # 打印对比
    print(f"\n{'='*80}")
    print("所有权重组合结果对比")
    print(f"{'='*80}")
    
    print(f"\n{'Config':<20} | Binary F1 | AUROC   | AUPRC   | Risk QWK | Combined")
    print("-" * 80)
    
    for result in all_results:
        config = result['config']
        m = result['metrics']
        combined = m['binary_f1'] + m['risk_qwk']
        
        print(f"{config['name']:<20} | {m['binary_f1']:.4f}   | {m['binary_auroc']:.4f} | "
              f"{m['binary_auprc']:.4f} | {m['risk_qwk']:.4f}  | {combined:.4f}")
    
    # 找到最佳配置
    best_result = max(all_results, key=lambda x: x['metrics']['binary_f1'] + x['metrics']['risk_qwk'])
    best_config = best_result['config']
    best_metrics = best_result['metrics']
    
    print(f"\n{'='*80}")
    print("最佳权重组合")
    print(f"{'='*80}")
    print(f"Config: {best_config['name']}")
    print(f"Alpha (Binary): {best_config['alpha']}, Beta (Risk): {best_config['beta']}")
    print(f"\nBinary F1:   {best_metrics['binary_f1']:.4f}")
    print(f"Binary AUROC: {best_metrics['binary_auroc']:.4f}")
    print(f"Binary AUPRC: {best_metrics['binary_auprc']:.4f}")
    print(f"Risk QWK:    {best_metrics['risk_qwk']:.4f}")
    
    # 对比基准
    print(f"\n{'='*80}")
    print("vs Baselines")
    print(f"{'='*80}")
    
    print(f"\nvs V13 (Multi-task):")
    print(f"  Binary F1:   91.38% → {best_metrics['binary_f1']*100:.2f}% ({best_metrics['binary_f1']*100 - 91.38:+.2f}%)")
    print(f"  Binary AUROC: 93.95% → {best_metrics['binary_auroc']*100:.2f}% ({best_metrics['binary_auroc']*100 - 93.95:+.2f}%)")
    print(f"  Risk QWK:    80.66% → {best_metrics['risk_qwk']*100:.2f}% ({best_metrics['risk_qwk']*100 - 80.66:+.2f}%)")
    
    print(f"\nvs XLR-Large:")
    print(f"  Binary F1:   88.63% → {best_metrics['binary_f1']*100:.2f}% ({best_metrics['binary_f1']*100 - 88.63:+.2f}%)")
    print(f"  Binary AUROC: 95.78% → {best_metrics['binary_auroc']*100:.2f}% ({best_metrics['binary_auroc']*100 - 95.78:+.2f}%)")
    
    print(f"\nvs Qwen3-8B:")
    print(f"  Binary F1:   89.27% → {best_metrics['binary_f1']*100:.2f}% ({best_metrics['binary_f1']*100 - 89.27:+.2f}%)")
    print(f"  Risk QWK:    80.21% → {best_metrics['risk_qwk']*100:.2f}% ({best_metrics['risk_qwk']*100 - 80.21:+.2f}%)")
    
    # 保存完整结果
    with open(f'{BASE_OUTPUT_DIR}/all_results.json', 'w') as f:
        json.dump({
            'all_configs': all_results,
            'best_config': best_config,
            'best_metrics': best_metrics
        }, f, indent=2)
    
    print(f"\n完整结果已保存: {BASE_OUTPUT_DIR}/all_results.json")
    print("="*80)


if __name__ == '__main__':
    main()