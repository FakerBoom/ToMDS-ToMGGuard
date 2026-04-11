"""
ToMGuard — central configuration

All paths, model name, and training hyperparameters in one place.
Override any value with an environment variable, or edit the defaults below.

Environment variables (all optional):
    TOMGUARD_ROOT        -- repository root (defaults to parent of this file)
    TOMGUARD_DATA_DIR    -- dataset directory (defaults to $ROOT/ToMDS)
    TOMGUARD_TRAIN_PATH  -- training set JSON (defaults to $DATA_DIR/train_dataset.json)
    TOMGUARD_TEST_PATH   -- test set JSON (defaults to $DATA_DIR/test_dataset.json)
    TOMGUARD_OUTPUT_DIR  -- checkpoint / results output dir
                            (defaults to $ROOT/tom_v21_weight_search)
    TOMGUARD_BASE_MODEL  -- HuggingFace model id or local path
                            (defaults to hfl/chinese-roberta-wwm-ext-large)
    TOMGUARD_BATCH_SIZE  -- training batch size (default 10)
    TOMGUARD_LR          -- learning rate (default 1.5e-5)
    TOMGUARD_NUM_EPOCHS  -- number of epochs (default 10)
    TOMGUARD_MAX_LENGTH  -- tokenizer max length (default 512)
    TOMGUARD_SEED        -- random seed (default 42)
    TOMGUARD_DEVICE      -- torch device (default cuda)
"""

import os

# ==================== Paths ====================
# Repository root: one level above this file (codes/config.py -> repo root)
_DEFAULT_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
REPO_ROOT = os.environ.get('TOMGUARD_ROOT', _DEFAULT_REPO_ROOT)

# Dataset directory. Expected to contain:
#   all_data.json, train_dataset.json, test_dataset.json
DATA_DIR = os.environ.get('TOMGUARD_DATA_DIR', os.path.join(REPO_ROOT, 'ToMDS'))

TRAIN_PATH = os.environ.get(
    'TOMGUARD_TRAIN_PATH',
    os.path.join(DATA_DIR, 'train_dataset.json'),
)
TEST_PATH = os.environ.get(
    'TOMGUARD_TEST_PATH',
    os.path.join(DATA_DIR, 'test_dataset.json'),
)

# Where training checkpoints and result JSONs are written.
OUTPUT_DIR = os.environ.get(
    'TOMGUARD_OUTPUT_DIR',
    os.path.join(REPO_ROOT, 'tom_v21_weight_search'),
)

# ==================== Model ====================
# HuggingFace model id or local directory. The paper uses a Chinese RoBERTa
# large backbone (hfl/chinese-roberta-wwm-ext-large). Earlier intermediate
# versions (v9, v20) used xlm-roberta-large.
BASE_MODEL = os.environ.get('TOMGUARD_BASE_MODEL', 'hfl/chinese-roberta-wwm-ext-large')

# ==================== Training ====================
BATCH_SIZE = int(os.environ.get('TOMGUARD_BATCH_SIZE', '10'))
LEARNING_RATE = float(os.environ.get('TOMGUARD_LR', '1.5e-5'))
NUM_EPOCHS = int(os.environ.get('TOMGUARD_NUM_EPOCHS', '10'))
MAX_LENGTH = int(os.environ.get('TOMGUARD_MAX_LENGTH', '512'))
SEED = int(os.environ.get('TOMGUARD_SEED', '42'))
DEVICE = os.environ.get('TOMGUARD_DEVICE', 'cuda')
