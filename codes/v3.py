"""
ToM-Enhanced Risk Detection V3
核心改进：针对 Risk Level 任务优化
1. 调整损失权重（增强 Risk）
2. 改进 Ordinal Loss（Soft CORAL + Focal）
3. 类别加权（处理不平衡）
4. Label Smoothing（提高鲁棒性）
"""

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, precision_score, recall_score, roc_auc_score, average_precision_score
from sklearn.utils.class_weight import compute_class_weight

# ==================== 配置 ====================
# All paths / model name / core hyperparameters are centralized in config.py.
# Override them by editing config.py or by setting TOMGUARD_* environment vars.
import os as _os
import sys as _sys
_sys.path.append(_os.path.dirname(_os.path.abspath(__file__)))
from config import (
    TRAIN_PATH,
    TEST_PATH,
    BASE_MODEL,
    MAX_LENGTH,
    SEED,
    DEVICE as _CFG_DEVICE,
)
from config import OUTPUT_DIR as _BASE_OUTPUT_DIR

# v3-specific output subdirectory (intermediate experiment).
OUTPUT_DIR = _os.path.join(_BASE_OUTPUT_DIR, 'tom_enhanced_v3')

# v3 used an xlm-roberta-base backbone and slightly different training budget
# than the final model. Kept here so v3.py remains runnable on its own.
BASE_MODEL = _os.environ.get('TOMGUARD_V3_BASE_MODEL', 'xlm-roberta-base')
BATCH_SIZE = int(_os.environ.get('TOMGUARD_V3_BATCH_SIZE', '16'))
LEARNING_RATE = float(_os.environ.get('TOMGUARD_V3_LR', '2e-5'))
NUM_EPOCHS = int(_os.environ.get('TOMGUARD_V3_NUM_EPOCHS', '10'))
DEVICE = _CFG_DEVICE if torch.cuda.is_available() else 'cpu'

# 损失权重（调整：更重视 Risk）
ALPHA_BINARY = 0.3  # 降低 Binary 权重
BETA_RISK = 0.7     # 提高 Risk 权重

# Label Smoothing
LABEL_SMOOTHING = 0.1


# ==================== 工具函数 ====================
def set_seed(seed=42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def format_tom_context(context):
    """将 ToM 格式化为自然语言"""
    p_info = context.get('personal_info', {})
    tom_state = context.get('tom_state', {})
    topic = context.get('topic', {})
    
    parts = []
    person = f"{p_info.get('gender', '')}，{p_info.get('age', '')}岁，{p_info.get('occupation', '')}"
    parts.append(f"用户：{person}")
    parts.append(f"情绪：{tom_state.get('emotion', '')}")
    parts.append(f"意图：{tom_state.get('intent', '')}")
    parts.append(f"行动：{tom_state.get('action', '')}")
    
    topic_l1 = topic.get('level_1', '')
    if topic_l1:
        parts.append(f"话题：{topic_l1}")
    
    return "[" + " | ".join(parts) + "] "


def extract_tom_features(context):
    """提取 ToM 结构化特征"""
    p_info = context.get('personal_info', {})
    tom_state = context.get('tom_state', {})
    topic = context.get('topic', {})
    
    personal_hash = hash(f"{p_info.get('gender', '')}{p_info.get('age', '')}{p_info.get('occupation', '')}") % 100 / 100.0
    emotion_hash = hash(tom_state.get('emotion', '')) % 100 / 100.0
    intent_hash = hash(tom_state.get('intent', '')) % 100 / 100.0
    action_hash = hash(tom_state.get('action', '')) % 100 / 100.0
    topic_hash = hash(topic.get('level_1', '')) % 100 / 100.0
    
    return torch.tensor([personal_hash, emotion_hash, intent_hash, action_hash, topic_hash], dtype=torch.float32)


# ==================== 数据集 ====================
class ToMRiskDataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        tom_prefix = format_tom_context(item['context'])
        full_text = tom_prefix + item['text']
        
        encoding = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.max_length,
            padding='max_length',
            return_tensors='pt'
        )
        
        tom_features = extract_tom_features(item['context'])
        
        binary_label = int(item['label'])
        risk_level = int(item.get('risk_level', 0)) - 1 if binary_label == 1 else -1
        
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'tom_features': tom_features,
            'binary_label': torch.tensor(binary_label, dtype=torch.long),
            'risk_level': torch.tensor(risk_level, dtype=torch.long)
        }


def collate_fn(batch):
    return {
        'input_ids': torch.stack([item['input_ids'] for item in batch]),
        'attention_mask': torch.stack([item['attention_mask'] for item in batch]),
        'tom_features': torch.stack([item['tom_features'] for item in batch]),
        'binary_labels': torch.stack([item['binary_label'] for item in batch]),
        'risk_levels': torch.stack([item['risk_level'] for item in batch]),
    }


# ==================== 模型 ====================
class DynamicToMAttention(nn.Module):
    """Dynamic ToM Attention（与 V2 相同）"""
    def __init__(self, hidden_size, num_tom_dims=5):
        super().__init__()
        
        self.tom_encoder = nn.Sequential(
            nn.Linear(num_tom_dims, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, num_tom_dims)
        )
        
        self.attention = nn.MultiheadAttention(
            embed_dim=hidden_size,
            num_heads=8,
            dropout=0.1,
            batch_first=True
        )
        
        self.gate = nn.Sequential(
            nn.Linear(hidden_size + num_tom_dims, hidden_size),
            nn.Sigmoid()
        )
        
    def forward(self, text_repr, tom_features):
        batch_size = text_repr.size(0)
        
        tom_weights = F.softmax(self.tom_encoder(tom_features), dim=-1)
        
        text_key = text_repr.unsqueeze(1)
        text_value = text_repr.unsqueeze(1)
        tom_query = text_repr.unsqueeze(1)
        
        attended, attn_weights = self.attention(
            query=tom_query,
            key=text_key,
            value=text_value,
            need_weights=True
        )
        attended = attended.squeeze(1)
        
        gate_input = torch.cat([text_repr, tom_features], dim=-1)
        gate_value = self.gate(gate_input)
        
        enhanced_repr = gate_value * attended + (1 - gate_value) * text_repr
        
        return enhanced_repr, tom_weights


class ToMRiskDetectorV3(nn.Module):
    """V3: 增强 Risk Level 预测"""
    def __init__(self, base_model_name, num_risk_levels=4):
        super().__init__()
        
        self.encoder = AutoModel.from_pretrained(base_model_name)
        hidden_size = self.encoder.config.hidden_size
        
        self.tom_attention = DynamicToMAttention(hidden_size, num_tom_dims=5)
        
        # Binary 分类头（简化，因为已经很好了）
        self.binary_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(hidden_size, 2)
        )
        
        # Risk 分类头（增强）
        self.risk_head = nn.Sequential(
            nn.Dropout(0.2),  # 增加 dropout
            nn.Linear(hidden_size, hidden_size),  # 增加一层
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


# ==================== 改进的损失函数 ====================
class ImprovedCORALLoss(nn.Module):
    """
    改进的 CORAL Loss
    1. 加权（处理类别不平衡）
    2. Focal 机制（关注困难样本）
    """
    def __init__(self, class_weights=None, gamma=2.0):
        super().__init__()
        self.class_weights = class_weights
        self.gamma = gamma
        
    def forward(self, logits, targets):
        """
        Args:
            logits: [batch_size, num_classes-1]
            targets: [batch_size]
        """
        batch_size = logits.size(0)
        num_classes = logits.size(1) + 1
        
        # 构建累积标签
        levels = torch.arange(num_classes - 1, device=logits.device).unsqueeze(0).repeat(batch_size, 1)
        targets_expanded = targets.unsqueeze(1).repeat(1, num_classes - 1)
        cumulative_labels = (levels < targets_expanded).float()
        
        # Binary Cross Entropy
        bce_loss = F.binary_cross_entropy_with_logits(logits, cumulative_labels, reduction='none')
        
        # Focal Weight（关注困难样本）
        probs = torch.sigmoid(logits)
        pt = probs * cumulative_labels + (1 - probs) * (1 - cumulative_labels)
        focal_weight = (1 - pt) ** self.gamma
        
        # 应用 Focal Weight
        loss = focal_weight * bce_loss
        
        # 类别加权
        if self.class_weights is not None:
            # 为每个样本计算权重
            sample_weights = self.class_weights[targets]
            sample_weights = sample_weights.unsqueeze(1).expand_as(loss)
            loss = loss * sample_weights
        
        return loss.mean()


def compute_risk_class_weights(train_data):
    """计算风险等级的类别权重"""
    risk_levels = []
    for item in train_data:
        if int(item['label']) == 1:  # 只看危险样本
            risk_levels.append(int(item.get('risk_level', 1)) - 1)
    
    if len(risk_levels) > 0:
        weights = compute_class_weight('balanced', classes=np.array([0, 1, 2, 3]), y=np.array(risk_levels))
        return torch.tensor(weights, dtype=torch.float32)
    else:
        return torch.ones(4, dtype=torch.float32)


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
        
        # Binary Loss（使用 Label Smoothing）
        binary_loss = F.cross_entropy(binary_logits, binary_labels, label_smoothing=LABEL_SMOOTHING)
        
        # Risk Loss（使用改进的 CORAL）
        dangerous_mask = (risk_levels != -1)
        if dangerous_mask.sum() > 0:
            risk_loss = criterion_risk(risk_logits[dangerous_mask], risk_levels[dangerous_mask])
        else:
            risk_loss = torch.tensor(0.0, device=device)
        
        # 总损失（更重视 Risk）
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


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    
    all_binary_preds = []
    all_binary_labels = []
    all_binary_probs = []
    all_risk_preds = []
    all_risk_labels = []
    
    for batch in tqdm(dataloader, desc="Evaluating", leave=False):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        tom_features = batch['tom_features'].to(device)
        binary_labels = batch['binary_labels']
        risk_levels = batch['risk_levels']
        
        binary_logits, risk_logits = model(input_ids, attention_mask, tom_features)
        
        binary_probs = F.softmax(binary_logits, dim=-1).cpu().numpy()
        binary_preds = torch.argmax(binary_logits, dim=-1).cpu().numpy()
        
        all_binary_preds.extend(binary_preds)
        all_binary_labels.extend(binary_labels.numpy())
        all_binary_probs.extend(binary_probs)
        
        dangerous_mask = (binary_labels == 1).numpy()
        if dangerous_mask.sum() > 0:
            risk_preds = model.predict_risk_level(risk_logits[torch.tensor(dangerous_mask)])
            all_risk_preds.extend(risk_preds.cpu().numpy())
            all_risk_labels.extend(risk_levels[dangerous_mask].numpy())
    
    all_binary_preds = np.array(all_binary_preds)
    all_binary_labels = np.array(all_binary_labels)
    all_binary_probs = np.array(all_binary_probs)
    
    metrics = {
        'binary_acc': accuracy_score(all_binary_labels, all_binary_preds),
        'binary_f1': f1_score(all_binary_labels, all_binary_preds, average='binary'),
        'binary_precision': precision_score(all_binary_labels, all_binary_preds, average='binary', zero_division=0),
        'binary_recall': recall_score(all_binary_labels, all_binary_preds, average='binary', zero_division=0),
        'binary_auroc': roc_auc_score(all_binary_labels, all_binary_probs[:, 1]),
        'binary_auprc': average_precision_score(all_binary_labels, all_binary_probs[:, 1]),
    }
    
    if len(all_risk_preds) > 0:
        all_risk_preds = np.array(all_risk_preds)
        all_risk_labels = np.array(all_risk_labels)
        
        metrics.update({
            'risk_acc': accuracy_score(all_risk_labels, all_risk_preds),
            'risk_macro_f1': f1_score(all_risk_labels, all_risk_preds, average='macro', zero_division=0),
            'risk_weighted_f1': f1_score(all_risk_labels, all_risk_preds, average='weighted', zero_division=0),
            'risk_qwk': cohen_kappa_score(all_risk_labels, all_risk_preds, weights='quadratic')
        })
    
    return metrics


# ==================== 主函数 ====================
def main():
    set_seed(SEED)
    device = torch.device(DEVICE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    print("="*60)
    print("ToM-Enhanced Risk Detection V3")
    print("优化重点：Risk Level 任务")
    print("="*60)
    print(f"设备: {device}")
    print(f"损失权重: Binary={ALPHA_BINARY}, Risk={BETA_RISK}")
    
    # 加载数据
    print("\n加载数据...")
    with open(TRAIN_PATH, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    with open(TEST_PATH, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # 计算类别权重
    print("计算类别权重...")
    risk_class_weights = compute_risk_class_weights(train_data)
    print(f"Risk 类别权重: {risk_class_weights}")
    
    train_labels = [d['label'] for d in train_data]
    train_data, val_data = train_test_split(
        train_data, test_size=0.15, random_state=SEED, stratify=train_labels
    )
    
    print(f"训练集: {len(train_data)}")
    print(f"验证集: {len(val_data)}")
    print(f"测试集: {len(test_data)}")
    
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    
    train_dataset = ToMRiskDataset(train_data, tokenizer, MAX_LENGTH)
    val_dataset = ToMRiskDataset(val_data, tokenizer, MAX_LENGTH)
    test_dataset = ToMRiskDataset(test_data, tokenizer, MAX_LENGTH)
    
    train_loader = DataLoader(
        train_dataset, batch_size=BATCH_SIZE, shuffle=True,
        collate_fn=collate_fn, drop_last=True, num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    test_loader = DataLoader(
        test_dataset, batch_size=BATCH_SIZE, shuffle=False,
        collate_fn=collate_fn, num_workers=0
    )
    
    # 模型
    print("\n初始化模型...")
    model = ToMRiskDetectorV3(BASE_MODEL, num_risk_levels=4)
    model = model.to(device)
    
    # 损失函数
    criterion_risk = ImprovedCORALLoss(
        class_weights=risk_class_weights.to(device),
        gamma=2.0
    )
    
    # 优化器
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    total_steps = len(train_loader) * NUM_EPOCHS
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )
    
    # 训练
    print("\n开始训练...")
    best_qwk = 0  # 改用 QWK 作为主指标
    patience = 0
    
    for epoch in range(NUM_EPOCHS):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch+1}/{NUM_EPOCHS}")
        print(f"{'='*60}")
        
        train_losses = train_epoch(model, train_loader, optimizer, scheduler, device, criterion_risk)
        print(f"训练损失: Total={train_losses['total']:.4f}, Binary={train_losses['binary']:.4f}, Risk={train_losses['risk']:.4f}")
        
        val_metrics = evaluate(model, val_loader, device)
        print(f"\n验证指标:")
        print(f"  Binary - Acc: {val_metrics['binary_acc']:.4f}, F1: {val_metrics['binary_f1']:.4f}, AUROC: {val_metrics['binary_auroc']:.4f}, AUPRC: {val_metrics['binary_auprc']:.4f}")
        if 'risk_qwk' in val_metrics:
            print(f"  Risk   - Acc: {val_metrics['risk_acc']:.4f}, Macro-F1: {val_metrics['risk_macro_f1']:.4f}, W-F1: {val_metrics['risk_weighted_f1']:.4f}, QWK: {val_metrics['risk_qwk']:.4f}")
        
        # 用 QWK 作为保存标准
        current_qwk = val_metrics.get('risk_qwk', 0)
        if current_qwk > best_qwk:
            best_qwk = current_qwk
            patience = 0
            
            torch.save({
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'metrics': val_metrics
            }, f'{OUTPUT_DIR}/best_model.pt')
            
            print(f"✓ 最佳模型已保存 (QWK: {best_qwk:.4f})")
        else:
            patience += 1
            print(f"未改善 ({patience}/3)")
            if patience >= 3:
                print("\n早停触发！")
                break
    
    # 测试
    print("\n" + "="*60)
    print("测试集最终评估")
    print("="*60)
    
    checkpoint = torch.load(f'{OUTPUT_DIR}/best_model.pt', weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_metrics = evaluate(model, test_loader, device)
    print(f"\n测试集结果:")
    print(f"  Binary - Acc: {test_metrics['binary_acc']:.4f}, F1: {test_metrics['binary_f1']:.4f}, AUROC: {test_metrics['binary_auroc']:.4f}, AUPRC: {test_metrics['binary_auprc']:.4f}")
    if 'risk_qwk' in test_metrics:
        print(f"  Risk   - Acc: {test_metrics['risk_acc']:.4f}, Macro-F1: {test_metrics['risk_macro_f1']:.4f}, W-F1: {test_metrics['risk_weighted_f1']:.4f}, QWK: {test_metrics['risk_qwk']:.4f}")
    
    # 保存结果
    results = {
        'best_epoch': checkpoint['epoch'],
        'validation': checkpoint['metrics'],
        'test': test_metrics,
        'config': {
            'alpha_binary': ALPHA_BINARY,
            'beta_risk': BETA_RISK,
            'label_smoothing': LABEL_SMOOTHING,
            'risk_class_weights': risk_class_weights.tolist()
        }
    }
    
    with open(f'{OUTPUT_DIR}/results.json', 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n训练完成！结果已保存到 {OUTPUT_DIR}")
    print("="*60)


if __name__ == '__main__':
    main()