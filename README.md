# AVID - Audio-Visual Identity Verification

多模态说话人验证 Baseline，融合 Speech 和 Face 模态进行身份验证。

## 项目结构

```
AVID/
├── config.py                    # 配置参数
├── utils.py                     # 工具函数 (EER, AUC, 绘图)
├── build_pairs.py               # 构建 verification pairs
├── extract_speech_embeddings.py # 提取 speech embedding
├── extract_face_embeddings.py   # 提取 face embedding
├── evaluate_verification.py     # Baseline 评估 (加权融合)
├── moe_fusion.py                # MoE 融合评估
├── run_all.py                   # 一键运行
└── README.md
```

## 依赖

```bash
pip install torch torchaudio speechbrain insightface opencv-python numpy scipy scikit-learn matplotlib tqdm
```

## 数据集

使用 VoxCeleb2 预处理子集：

| 项目 | 详情 |
|------|------|
| **Speakers** | 100 (Train: 70, Val: 10, Test: 20) |
| **每Speaker Segments** | ≤50 (均衡化) |
| **数据格式** | 16kHz audio + 112x112 face video |

数据目录结构：
```
data/
├── manifest.csv
├── audio/{speaker}/{video}/{segment}.flac
└── faces/{speaker}/{video}/{segment}.mp4
```

## 使用方法

### 预处理 (100 speakers)

```bash
cd /root/autodl-tmp/auto_avsr/preparation
python preprocess_vox2_multimodal.py \
    --vid-dir /root/autodl-tmp/voxceleb2_hf/dev/mp4 \
    --aud-dir /root/autodl-tmp/vox2_audio_flac \
    --output-dir /root/autodl-tmp/vox2_preprocessed_100 \
    --speaker-list vox_subset_100.id \
    --max-segments-per-speaker 50 \
    --detector mediapipe \
    --resume
```

### Baseline 流程

```bash
cd /root/autodl-tmp/AVID
python build_pairs.py
python extract_speech_embeddings.py
python extract_face_embeddings.py
python evaluate_verification.py --split test
```

### MoE 融合

```bash
python moe_fusion.py --split test --epochs 50
```

## 模型

| 模态 | 模型 | Embedding 维度 |
|------|------|----------------|
| Speech | SpeechBrain ECAPA-TDNN | 192 |
| Face | InsightFace ArcFace | 512 |

## 融合策略

### Baseline: Score-level Weighted Fusion

```
fusion_score = α × speech_score + (1 - α) × face_score
```

### MoE: Quality-Guided Mixture-of-Experts

- **FaceExpert**: 只用人脸相似度
- **VoiceExpert**: 只用声纹相似度
- **MultimodalExpert**: 人脸 + 声纹相似度
- **Gating Network**: 根据质量信号决定 Expert 权重

输入特征：
- `q_f`: 人脸质量 (embedding 范数)
- `q_s`: 声纹质量 (embedding 范数)
- `c`: AV 一致性 (暂用 mock=1.0)
- `sim_f`, `sim_s`: 相似度分数

## 之前实验结果 (20 speakers)

| 模态 | Val EER | Val AUC | Test EER | Test AUC |
|------|---------|---------|----------|----------|
| Speech-only | 6.67% | 0.9900 | 5.33% | 0.9783 |
| Face-only | 4.00% | 0.9925 | 7.33% | 0.9645 |
| **Fusion** | **1.33%** | **0.9979** | **2.67%** | **0.9948** |

## License

MIT