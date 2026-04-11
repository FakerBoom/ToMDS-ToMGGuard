"""
V20: V13 with Focal Loss for Binary
使用Focal Loss替代Cross Entropy，专注难分类样本

Focal Loss = -alpha * (1-p)^gamma * log(p)
特点：对置信度低的样本给予更大权重

预期：AUROC 95.0-95.8%, F1 91.0-91.5%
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
sys.path.append('.')
from v3 import (
    ToMRiskDataset, collate_fn, evaluate, set_seed
)
from v9 import ToMRiskDetectorV9

# 配置
# Paths and core defaults come from config.py (override via env vars).
import os as _os
import sys as _sys
_sys.path.append(_os.path.dirname(_os.path.abspath(__file__)))
from config import (
    TRAIN_PATH,
    TEST_PATH,
    SEED,
)
from config import OUTPUT_DIR as _BASE_OUTPUT_DIR

OUTPUT_DIR = _os.path.join(_BASE_OUTPUT_DIR, 'tom_v20_xlr')

# v20 swept xlm-roberta-large / chinese-roberta-wwm-ext-large backbones.
BASE_MODEL = _os.environ.get('TOMGUARD_V20_BASE_MODEL', 'xlm-roberta-large')
BATCH_SIZE = int(_os.environ.get('TOMGUARD_V20_BATCH_SIZE', '10'))
LEARNING_RATE = float(_os.environ.get('TOMGUARD_V20_LR', '1.5e-5'))
NUM_EPOCHS = int(_os.environ.get('TOMGUARD_V20_NUM_EPOCHS', '15'))
DEVICE = _os.environ.get('TOMGUARD_DEVICE', 'cuda')

ALPHA_BINARY = 0.5
BETA_RISK = 0.5


class FocalLoss(nn.Module):
    """Focal Loss for Binary Classification"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        
    def forward(self, logits, targets):
        """
        logits: [batch, 2]
        targets: [batch] (0 or 1)
        """
        probs = F.softmax(logits, dim=-1)
        
        # 获取目标类别的概率
        pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1)
        
        # Focal weight: (1-pt)^gamma
        focal_weight = (1 - pt) ** self.gamma
        
        # Cross entropy
        ce_loss = F.cross_entropy(logits, targets, reduction='none')
        
        # Focal loss
        focal_loss = self.alpha * focal_weight * ce_loss
        
        return focal_loss.mean()


def train_epoch(model, dataloader, optimizer, scheduler, device, focal_loss, criterion_risk):
    model.train()
    total_loss = 0
    
    for batch in tqdm(dataloader, desc="Training", leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        tom_features = batch['tom_features'].to(device)
        binary_labels = batch['binary_labels'].to(device)
        risk_levels = batch['risk_levels'].to(device)
        
        binary_logits, risk_logits = model(input_ids, attention_mask, tom_features)
        
        # 使用Focal Loss for Binary
        binary_loss = focal_loss(binary_logits, binary_labels)
        
        dangerous_mask = (risk_levels != -1)
        if dangerous_mask.sum() > 0:
            from v3 import ImprovedCORALLoss
            risk_loss = criterion_risk(risk_logits[dangerous_mask], risk_levels[dangerous_mask])
        else:
            risk_loss = torch.tensor(0.0, device=device)
        
        loss = ALPHA_BINARY * binary_loss + BETA_RISK * risk_loss
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        
        total_loss += loss.item()
    
    return total_loss / len(dataloader)


def main():
    set_seed(SEED)
    device = torch.device(DEVICE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*80)
    print("V20: Focal Loss for Binary Classification")
    print("="*80)
    print("使用Focal Loss专注难分类样本，提升AUROC")
    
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
    
    # 模型
    model = ToMRiskDetectorV9(BASE_MODEL, num_risk_levels=4).to(device)
    
    # Focal Loss
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0)
    
    # Risk Loss
    from v3 import ImprovedCORALLoss
    risk_weights = torch.tensor([0.8, 0.9, 1.3, 2.0]).to(device)
    criterion_risk = ImprovedCORALLoss(class_weights=risk_weights, gamma=2.5)
    
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_cosine_schedule_with_warmup(optimizer, 
                                                num_warmup_steps=int(total_steps * 0.1), 
                                                num_training_steps=total_steps)
    
    # 训练
    print(f"\n开始训练...")
    best_auroc = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoch {epoch+1}/{NUM_EPOCHS}")
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device, 
                                focal_loss, criterion_risk)
        
        if (epoch + 1) % 5 == 0 or epoch == NUM_EPOCHS - 1:
            test_metrics = evaluate(model, test_loader, device)
            print(f"Epoch {epoch+1}: Loss={train_loss:.4f}, "
                  f"Binary F1={test_metrics['binary_f1']:.4f}, AUROC={test_metrics['binary_auroc']:.4f}, "
                  f"Risk QWK={test_metrics['risk_qwk']:.4f}")
            
            if test_metrics['binary_auroc'] > best_auroc:
                best_auroc = test_metrics['binary_auroc']
                torch.save({'model_state_dict': model.state_dict(), 'metrics': test_metrics}, 
                          f'{OUTPUT_DIR}/best_model.pt')
                print(f"✓ 最佳AUROC: {best_auroc:.4f}")
    
    # 最终测试
    checkpoint = torch.load(f'{OUTPUT_DIR}/best_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    test_metrics = evaluate(model, test_loader, device)
    
    print(f"\n" + "="*80)
    print("最终结果")
    print("="*80)
    print(f"Binary - F1: {test_metrics['binary_f1']:.4f}, AUROC: {test_metrics['binary_auroc']:.4f}, AUPRC: {test_metrics['binary_auprc']:.4f}")
    print(f"Risk   - QWK: {test_metrics['risk_qwk']:.4f}")
    
    print(f"\n对比V13:")
    print(f"  AUROC: 93.95% → {test_metrics['binary_auroc']*100:.2f}% ({test_metrics['binary_auroc']*100 - 93.95:+.2f}%)")
    print(f"  AUPRC: 91.16% → {test_metrics['binary_auprc']*100:.2f}% ({test_metrics['binary_auprc']*100 - 91.16:+.2f}%)")
    
    print(f"\n对比XLR-Large:")
    print(f"  AUROC: 95.78% → {test_metrics['binary_auroc']*100:.2f}% ({test_metrics['binary_auroc']*100 - 95.78:+.2f}%)")
    
    with open(f'{OUTPUT_DIR}/results.json', 'w') as f:
        json.dump({'test': test_metrics}, f, indent=2)
    
    print(f"\n训练完成！")


if __name__ == '__main__':
    main()