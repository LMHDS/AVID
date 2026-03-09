"""
Configuration for Multimodal Video Identity Verification
"""

import os

# ========== 数据路径 ==========
DATA_ROOT = "/root/autodl-tmp/vox2_preprocessed"
MANIFEST_PATH = os.path.join(DATA_ROOT, "manifest.csv")

# ========== 输出路径 ==========
OUTPUT_ROOT = "/root/autodl-tmp/verification"
PAIRS_DIR = os.path.join(OUTPUT_ROOT, "pairs")
EMBEDDING_DIR = os.path.join(OUTPUT_ROOT, "embeddings")
RESULTS_DIR = os.path.join(OUTPUT_ROOT, "results")

# ========== Embedding 缓存路径 ==========
SPEECH_EMB_DIR = os.path.join(EMBEDDING_DIR, "speech")
FACE_EMB_DIR = os.path.join(EMBEDDING_DIR, "face")

# ========== 数据集划分 ==========
# 20 speakers: 14 train, 3 val, 3 test
TRAIN_SPEAKERS = None  # 将由脚本自动划分
VAL_SPEAKERS = None
TEST_SPEAKERS = None

# ========== Pair 构建参数 ==========
POS_PAIRS_PER_SPEAKER = 50  # 每个 speaker 生成多少正样本对
NEG_RATIO = 1  # 负样本:正样本 = 1:1

# ========== Embedding 参数 ==========
SPEECH_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
FACE_NUM_FRAMES = 8  # 每个视频采样多少帧

# ========== 评估参数 ==========
FUSION_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ========== 创建目录 ==========
for dir_path in [PAIRS_DIR, EMBEDDING_DIR, SPEECH_EMB_DIR, FACE_EMB_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)