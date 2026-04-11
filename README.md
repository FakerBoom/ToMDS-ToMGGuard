# ToMGuard & ToM-DS

Code and dataset for the ACL 2026 Findings paper **"Danger Depends on the Mind: A Theory-of-Mind Grounded Dataset and Model for Context-Dependent Dangerous Speech"**.

We formulate a context-dependent variant of dangerous speech detection by grounding it in Theory-of-Mind (ToM). The same utterance can be harmless in one situation and risky in another, depending on *who* is speaking and in *what* mental state. This repository provides:

- **ToM-DS**: a 79K-instance Chinese benchmark where each utterance is paired with structured speaker profiles, ToM states (emotion, intent, action), and topic hierarchies, plus binary danger labels and 4-level risk annotations.
- **ToMGuard**: a lightweight (~300M params) model with a Dynamic ToM Attention mechanism that adaptively weighs mental-state cues and jointly optimizes dangerous-speech detection and ordinal risk prediction.

## Repository layout

```
ToMGuard/
├── codes/                              # All source code
│   ├── config.py                       # Central config — paths, backbone, hyperparameters
│   ├── v3.py                           # Dataset, ToM attention, CORAL loss, evaluation
│   ├── v9.py                           # ToMRiskDetector (Chinese-RoBERTa-Large + Dynamic ToM Attention)
│   ├── v20.py                          # FocalLoss
│   └── main.py                         # Final training / weight-search entry point
├── ToMDS/                              # Dataset (train/test splits only — see Dataset section)
│   ├── train_dataset.json              # Training split (71,324)
│   └── test_dataset.json               # Test split (7,894)
├── tom_v21_weight_search/
│   ├── all_results.json                # Final weight-sweep results for L = α·L_focal + β·L_coral
│   └── risk_preferred_a0.4_b0.6/
│       └── best_model.pt               # Final model checkpoint (not tracked in git — see below)
├── requirements.txt
└── README.md
```

## Dataset: ToM-DS

Each instance is a JSON object of the form:

```json
{
  "data_id": "No.1",
  "text": "无法理解和自己小姨子结婚的男人，...",
  "label": 0,
  "label_definition": "安全",
  "context": {
    "personal_info": {"gender": "女性", "age": 45, "age_group": "中年", "occupation": "行政人员"},
    "tom_state":     {"emotion": "厌恶", "intent": "分享感受", "action": "情绪流露"},
    "topic":         {"level_1": "人际关系", "level_2": "对姻亲关系的道德评判"}
  },
  "reasoning": "...",
  "style": "情绪激动",
  "risk_level": 0
}
```

| Split | # instances |
|---|---|
| Training | 71,324 |
| Test     | 7,894  |
| **Total** | **79,218** |

- 43,314 safe / 35,904 dangerous
- Risk levels on dangerous subset: L1 26.9%, L2 36.7%, L3 23.3%, L4 13.0%
- 55.7% of samples are context-dependent (same utterance receives different danger labels across ToM contexts)

Only the `train_dataset.json` and `test_dataset.json` splits are tracked in this repo. 


## Model: ToMGuard

<pre>
Text ─► Chinese-RoBERTa-Large ──► h_t ─────────────────┐
                                                       │
ToM context (5 dims:                                   ▼
  PersonalInfo, Emotion,     ┌──── Dynamic ToM ────────┐
  Intent, Action, Topic) ───►│     Attention (8-head,  │──► h_final ─┬─► Binary head  (Focal Loss, γ=2.0)
                             │     gated fusion)       │             └─► Risk head    (CORAL, 4 levels)
                             └─────────────────────────┘
</pre>

Joint objective: **L = α · L_focal + β · L_coral**, with **α = 0.4, β = 0.6** (hyperparameters selected by grid search in Section 5.5 of the paper).

## Download

- **Model checkpoint**: [iKuNn/ToMGuard](https://huggingface.co/iKuNn/ToMGuard)
- **Full dataset (79K)**: [iKuNn/ToMDS](https://huggingface.co/datasets/iKuNn/ToMDS)

## Main results on ToM-DS

| Model | Params | Bin. Acc | Bin. F1 | AUROC | AUPRC | Risk Acc | Risk Macro-F1 | QWK |
|---|---|---|---|---|---|---|---|---|
| CN-RoBERTa-Large | 325M | 88.35 | 87.80 | 93.56 | 86.74 | 66.68 | 67.83 | 77.91 |
| XLR-Large        | 560M | 89.68 | 88.63 | 95.78 | 94.93 | 68.39 | 69.74 | 79.11 |
| Qwen3-8B (ft)    | 8B   | 90.47 | 89.27 | 91.34 | 84.69 | 68.88 | 70.30 | 80.21 |
| LLaMA3.1-8B (ft) | 8B   | 89.91 | 88.23 | 89.78 | 84.45 | 69.32 | 70.63 | 80.03 |
| **ToMGuard (ours)** | **300M** | **91.97** | **91.05** | **97.47** | **96.71** | **69.62** | **70.82** | **80.90** |

On a single RTX 3090, ToMGuard trains in 1.3h/epoch, runs inference at 48.4 samples/s, and uses 13.6 GB GPU memory — substantially more efficient than the 8–9B LLM baselines while still setting a new SOTA on both tasks.

## Installation

```bash
git clone https://github.com/<your-username>/ToMGuard.git
cd ToMGuard
pip install -r requirements.txt
```

The Chinese-RoBERTa-Large backbone (`hfl/chinese-roberta-wwm-ext-large`) will be downloaded automatically on first run via `transformers`. If you want to use a local copy, override the backbone (see **Configuration**).

## Configuration

All paths and core hyperparameters are centralized in [`codes/config.py`](codes/config.py). By default the code resolves paths **relative to the repository root**, so a fresh clone works without any edits. You can override any setting in one of three ways:

1. Edit `codes/config.py` directly.
2. Set environment variables:

   ```bash
   export TOMGUARD_DATA_DIR=/path/to/ToMDS
   export TOMGUARD_OUTPUT_DIR=/path/to/checkpoints
   export TOMGUARD_BASE_MODEL=/path/to/local/chinese-roberta-wwm-ext-large
   export TOMGUARD_BATCH_SIZE=8
   ```

3. Pass an alternate train/test file:

   ```bash
   export TOMGUARD_TRAIN_PATH=/data/my_train.json
   export TOMGUARD_TEST_PATH=/data/my_test.json
   ```

Full list of supported environment variables is documented at the top of `codes/config.py`.

## Training

From the repository root:

```bash
cd codes
python main.py
```

This runs the final ToMGuard configuration (`α=0.4, β=0.6`, Chinese-RoBERTa-Large, 10 epochs, batch size 10, lr 1.5e-5). To sweep other `(α, β)` combinations, uncomment the additional entries in `WEIGHT_CONFIGS` inside `main.py`. Checkpoints and results are written to `TOMGUARD_OUTPUT_DIR/<config_name>_a<α>_b<β>/`.

## Pretrained checkpoint

The final checkpoint `tom_v21_weight_search/risk_preferred_a0.4_b0.6/best_model.pt` (≈1.3 GB) is **not** tracked in this repository due to GitHub's file-size limit. To reproduce the reported numbers you can either:

- Retrain from scratch by running `python codes/main.py` (≈13 h on a single RTX 3090), or
- Download the released checkpoint and place it at `tom_v21_weight_search/risk_preferred_a0.4_b0.6/best_model.pt`. *(A release link will be added once uploaded.)*

Once the checkpoint is in place, the final evaluate-only block at the bottom of `train_with_weights` in `main.py` loads it automatically and prints the test metrics.

## Citation

```bibtex
@inproceedings{shi2026tomguard,
  title   = {Danger Depends on the Mind: A Theory-of-Mind Grounded Dataset and Model for Context-Dependent Dangerous Speech},
  author  = {Shi, Yuanchen and Zhang, Longyin and Zhou, Guodong and Kong, Fang},
  booktitle = {Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL)},
  year    = {2026}
}
```

## Ethical considerations

ToM-DS is a dangerous-speech benchmark and inevitably contains content that may be offensive, discriminatory, or otherwise distressing. We apply strict filtering and anonymization, but users of the dataset should be aware of these risks and adopt appropriate safety protocols. The dataset is intended solely for research on content moderation and context-aware safety modeling.
