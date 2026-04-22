"""
Configuration for Multimodal Video Identity Verification
"""

import os

# ========== 数据路径 ==========
DATA_ROOT = "/root/autodl-tmp/vox2_preprocessed_100"
MANIFEST_PATH = os.path.join(DATA_ROOT, "manifest.csv")

# ========== 输出路径 ==========
OUTPUT_ROOT = "/root/autodl-tmp/AVID"
PAIRS_DIR = os.path.join(OUTPUT_ROOT, "pairs")
EMBEDDING_DIR = os.path.join(OUTPUT_ROOT, "embeddings")
RESULTS_DIR = os.path.join(OUTPUT_ROOT, "results")

# ========== Embedding 缓存路径 ==========
SPEECH_EMB_DIR = os.path.join(EMBEDDING_DIR, "speech")
FACE_EMB_DIR = os.path.join(EMBEDDING_DIR, "face")
SYNCNET_DIR = os.path.join(EMBEDDING_DIR, "syncnet")

# ========== 数据集划分 ==========
# 100 speakers: 70 train, 10 val, 20 test
TRAIN_SPEAKERS = None  # 将由脚本自动划分 (70 speakers)
VAL_SPEAKERS = None    # 10 speakers
TEST_SPEAKERS = None   # 20 speakers

# ========== Pair 构建参数 ==========
POS_PAIRS_PER_SPEAKER = 10  # 每个 speaker 生成多少正样本对 (降低冗余)
NEG_RATIO = 1  # 负样本:正样本 = 1:1

# ========== Embedding 参数 ==========
SPEECH_MODEL = "speechbrain/spkrec-ecapa-voxceleb"
FACE_NUM_FRAMES = 8  # 每个视频采样多少帧

# ========== 评估参数 ==========
FUSION_ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]

# ========== 创建目录 ==========
for dir_path in [PAIRS_DIR, EMBEDDING_DIR, SPEECH_EMB_DIR, FACE_EMB_DIR, SYNCNET_DIR, RESULTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)