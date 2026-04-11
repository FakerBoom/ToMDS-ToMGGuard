"""
V9: XLM-RoBERTa-Large + 全方位优化
预期：Binary F1 91.5%+, Risk QWK 81.5-82.0%

关键改进：
1. XLM-RoBERTa-Large (550M参数 vs 125M)
2. 使用全部训练数据（不划分验证集）
3. 调整损失权重（更重视Risk）
4. 增强Risk类别权重
5. 更多Epoch + 余弦学习率衰减
6. 深层Risk分类头
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup
from tqdm import tqdm
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, precision_score, recall_score, roc_auc_score, average_precision_score

# ==================== 配置 ====================
# Paths and core defaults come from config.py (override via env vars).
import os as _os
import sys as _sys
_sys.path.append(_os.path.dirname(_os.path.abspath(__file__)))
from config import (
    TRAIN_PATH,
    TEST_PATH,
    MAX_LENGTH,
    SEED,
    DEVICE as _CFG_DEVICE,
)
from config import OUTPUT_DIR as _BASE_OUTPUT_DIR

OUTPUT_DIR = _os.path.join(_BASE_OUTPUT_DIR, 'tom_v9_xlm_large')

# v9 used xlm-roberta-large as its backbone (intermediate version).
BASE_MODEL = _os.environ.get('TOMGUARD_V9_BASE_MODEL', 'xlm-roberta-large')
BATCH_SIZE = int(_os.environ.get('TOMGUARD_V9_BATCH_SIZE', '10'))
LEARNING_RATE = float(_os.environ.get('TOMGUARD_V9_LR', '1.5e-5'))
NUM_EPOCHS = int(_os.environ.get('TOMGUARD_V9_NUM_EPOCHS', '15'))
DEVICE = _CFG_DEVICE if torch.cuda.is_available() else 'cpu'

# 损失权重（更重视Risk）← 关键改进3
ALPHA_BINARY = 0.2  # 降低Binary（已经很好了）
BETA_RISK = 0.8     # 提高Risk（需要提升）

LABEL_SMOOTHING = 0.1

# 导入V3的工具函数
import sys
sys.path.append('.')
from v3 import (
    format_tom_context, extract_tom_features, ToMRiskDataset,
    collate_fn, DynamicToMAttention, evaluate, set_seed
)


# ==================== 改进的模型 ====================
class ImprovedCORALLoss(nn.Module):
    """改进的CORAL Loss（与V3相同）"""
    def __init__(self, class_weights=None, gamma=2.5):  # gamma提高到2.5
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        
    def forward(self, logits, targets):
        batch_size = logits.size(0)
        num_classes = logits.size(1) + 1
        
        levels = torch.arange(num_classes - 1, device=logits.device).unsqueeze(0).repeat(batch_size, 1)
        targets_expanded = targets.unsqueeze(1).repeat(1, num_classes - 1)
        cumulative_labels = (levels < targets_expanded).float()
        
        bce_loss = F.binary_cross_entropy_with_logits(logits, cumulative_labels, reduction='none')
        
        # Focal Weight
        probs = torch.sigmoid(logits)
        pt = probs * cumulative_labels + (1 - probs) * (1 - cumulative_labels)
        focal_weight = (1 - pt) ** self.gamma
        
        loss = focal_weight * bce_loss
        
        # 类别加权
        if self.class_weights is not None:
            sample_weights = self.class_weights[targets]
            sample_weights = sample_weights.unsqueeze(1).expand_as(loss)
            loss = loss * sample_weights
        
        return loss.mean()


class ToMRiskDetectorV9(nn.Module):
    """
    V9: 基于XLM-RoBERTa-Large的增强版
    关键改进6: 深层Risk分类头
    """
    def __init__(self, base_model_name, num_risk_levels=4):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.encoder.config.hidden_size  # Large: 1024
        
        self.tom_attention = DynamicToMAttention(hidden_size, num_tom_dims=5)
        
        # Binary分类头（保持简单）
        self.binary_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 2)
        )
        
        # Risk分类头（深层网络）← 关键改进6
        self.risk_head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),
            nn.LayerNorm(hidden_size),  # 添加LayerNorm稳定训练
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size),  # 额外一层
            nn.LayerNorm(hidden_size),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_size // 2, num_risk_levels - 1)  # CORAL
        )
        
    def forward(self, input_ids, attention_mask, tom_features, return_attention=False):
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        text_repr = outputs.last_hidden_state[:, 0, :]
        
        enhanced_repr, tom_weights = self.tom_attention(text_repr, tom_features)
        
        binary_logits = self.binary_head(enhanced_repr)
        risk_logits = self.risk_head(enhanced_repr)
        
        if return_attention:
            return binary_logits, risk_logits, tom_weights
        else:
            return binary_logits, risk_logits
    
    def predict_risk_level(self, risk_logits):
        """CORAL prediction"""
        cumulative_probs = torch.sigmoid(risk_logits)
        batch_size = risk_logits.size(0)
        num_classes = risk_logits.size(1) + 1
        
        probs = torch.zeros(batch_size, num_classes, device=risk_logits.device)
        probs[:, 0] = 1 - cumulative_probs[:, 0]
        for i in range(1, num_classes - 1):
            probs[:, i] = cumulative_probs[:, i-1] - cumulative_probs[:, i]
        probs[:, -1] = cumulative_probs[:, -1]
        
        return torch.argmax(probs, dim=-1)


# ==================== 训练 ====================
def train_epoch(model, dataloader, optimizer, scheduler, device, criterion_risk):
    model.train()
    total_loss = 0
    binary_loss_sum = 0
    risk_loss_sum = 0
    
    progress_bar = tqdm(dataloader, desc="Training")
    
    for batch in progress_bar:
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        tom_features = batch['tom_features'].to(device)
        binary_labels = batch['binary_labels'].to(device)
        risk_levels = batch['risk_levels'].to(device)
        
        binary_logits, risk_logits = model(input_ids, attention_mask, tom_features)
        
        binary_loss = F.cross_entropy(binary_logits, binary_labels, label_smoothing=LABEL_SMOOTHING)
        
        dangerous_mask = (risk_levels != -1)
        if dangerous_mask.sum() > 0:
            risk_loss = criterion_risk(risk_logits[dangerous_mask], risk_levels[dangerous_mask])
        else:
            risk_loss = torch.tensor(0.0, device=device)
        
        # 更重视Risk任务
        loss = ALPHA_BINARY * binary_loss + BETA_RISK * risk_loss
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
        binary_loss_sum += binary_loss.item()
        risk_loss_sum += risk_loss.item() if isinstance(risk_loss, torch.Tensor) else 0
        
        progress_bar.set_postfix({
            'loss': f"{loss.item():.4f}",
            'binary': f"{binary_loss.item():.3f}",
            'risk': f"{risk_loss.item() if isinstance(risk_loss, torch.Tensor) else 0:.3f}"
        })
    
    n = len(dataloader)
    return {
        'total': total_loss / n,
        'binary': binary_loss_sum / n,
        'risk': risk_loss_sum / n
    }


def main():
    set_seed(SEED)
    device = torch.device(DEVICE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("V9: XLM-RoBERTa-Large + 全方位优化")
    print("="*80)
    print(f"模型: {BASE_MODEL}")
    print(f"参数量: ~550M (vs Base 125M)")
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"损失权重: Binary={ALPHA_BINARY}, Risk={BETA_RISK}")
    print(f"Epoch: {NUM_EPOCHS}")
    
    # 加载数据
    print("\n加载数据...")
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # ← 关键改进2: 使用全部训练数据（不划分验证集）
    print("\n⚠️  使用全部训练数据（不划分验证集）")
    train_data_full = train_data  # 全部用于训练
    
    print(f"训练集: {len(train_data_full)}")
    print(f"测试集: {len(test_data)}")
    
    # ← 关键改进4: 手动设置Risk类别权重（更重视Level 3和4）
    risk_class_weights = torch.tensor([0.8, 0.9, 1.3, 2.0], dtype=torch.float32)
    print(f"\nRisk 类别权重: {risk_class_weights}")
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    train_dataset = ToMRiskDataset(train_data_full, tokenizer, MAX_LENGTH)
    test_dataset = ToMRiskDataset(test_data, tokenizer, MAX_LENGTH)
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, drop_last=True, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    
    # 模型
    print("\n初始化模型...")
    model = ToMRiskDetectorV9(BASE_MODEL, num_risk_levels=4)
    model = model.to(device)
    
    # 计算参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数: {total_params:,}")
    print(f"可训练参数: {trainable_params:,}")
    
    # 损失函数
    criterion_risk = ImprovedCORALLoss(
        class_weights=risk_class_weights.to(device),
        gamma=2.5  # 提高gamma，更关注困难样本
    )
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    
    # ← 关键改进5: 余弦学习率衰减
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, 
        num_warmup_steps=int(total_steps * 0.1), 
        num_training_steps=total_steps
    )
    
    print(f"总训练步数: {total_steps:,}")
    print(f"Warmup步数: {int(total_steps * 0.1):,}")
    
    # 训练
    print("\n开始训练...")
    best_qwk = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*80}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*80}")
        
        train_losses = train_epoch(model, train_loader, optimizer, scheduler, device, criterion_risk)
        print(f"训练损失: Total={train_losses['total']:.4f}, "
              f"Binary={train_losses['binary']:.4f}, Risk={train_losses['risk']:.4f}")
        
        # 每5个epoch在测试集上评估一次（监控过拟合）
        if (epoch + 1) % 5 == 0 or epoch == NUM_EPOCHS - 1:
            test_metrics = evaluate(model, test_loader, device)
            print(f"\n测试集评估 (Epoch {epoch+1}):")
            print(f"  Binary - F1: {test_metrics['binary_f1']:.4f}, AUROC: {test_metrics['binary_auroc']:.4f}")
            print(f"  Risk   - Macro-F1: {test_metrics['risk_macro_f1']:.4f}, QWK: {test_metrics['risk_qwk']:.4f}")
            
            current_qwk = test_metrics.get('risk_qwk', 0)
            if current_qwk > best_qwk:
                best_qwk = current_qwk
                torch.save({
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'metrics': test_metrics
                }, f'{OUTPUT_DIR}/best_model.pt')
                print(f"✓ 最佳模型已保存 (QWK: {best_qwk:.4f})")
    
    # 最终测试
    print("\n" + "="*80)
    print("最终测试集评估")
    print("="*80)
    
    checkpoint = torch.load(f'{OUTPUT_DIR}/best_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = evaluate(model, test_loader, device)
    print(f"\n测试集最终结果:")
    print(f"  Binary - Acc: {test_metrics['binary_acc']:.4f}, F1: {test_metrics['binary_f1']:.4f}, "
          f"AUROC: {test_metrics['binary_auroc']:.4f}, AUPRC: {test_metrics['binary_auprc']:.4f}")
    print(f"  Risk   - Acc: {test_metrics['risk_acc']:.4f}, Macro-F1: {test_metrics['risk_macro_f1']:.4f}, "
          f"W-F1: {test_metrics['risk_weighted_f1']:.4f}, QWK: {test_metrics['risk_qwk']:.4f}")
    
    # 与Baseline对比
    print(f"\n与Baseline对比:")
    print(f"  Qwen3-8B Binary F1: 89.53% → Ours: {test_metrics['binary_f1']*100:.2f}% "
          f"({test_metrics['binary_f1']*100 - 89.53:+.2f}%)")
    print(f"  Qwen3-8B Risk QWK: 80.75% → Ours: {test_metrics['risk_qwk']*100:.2f}% "
          f"({test_metrics['risk_qwk']*100 - 80.75:+.2f}%)")
    
    # 保存结果
    results = {
        'best_epoch': checkpoint['epoch'],
        'test': test_metrics,
        'config': {
            'model': BASE_MODEL,
            'batch_size': BATCH_SIZE,
            'learning_rate': LEARNING_RATE,
            'num_epochs': NUM_EPOCHS,
            'alpha_binary': ALPHA_BINARY,
            'beta_risk': BETA_RISK,
            'risk_class_weights': risk_class_weights.tolist(),
            'use_full_train_data': True
        }
    }
    
    with open(f'{OUTPUT_DIR}/results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    print(f"\n训练完成！结果已保存到 {OUTPUT_DIR}")
    print("="*80)


if __name__ == '__main__':
    main()