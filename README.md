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
├── evaluate_verification.py     # 评估脚本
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
| **Speakers** | 20 (Train: 14, Val: 3, Test: 3) |
| **Segments** | 10,692 |
| **数据格式** | 16kHz audio + 112x112 face video |

数据目录结构：
```
data/
├── manifest.csv
├── audio/{speaker}/{video}/{segment}.flac
└── faces/{speaker}/{video}/{segment}.mp4
```

## 使用方法

```bash
# 一键运行
python run_all.py

# 或分步运行
python build_pairs.py
python extract_speech_embeddings.py
python extract_face_embeddings.py
python evaluate_verification.py --split test
```

## 模型

| 模态 | 模型 | Embedding 维度 |
|------|------|----------------|
| Speech | SpeechBrain ECAPA-TDNN | 192 |
| Face | InsightFace ArcFace | 512 |

## 融合策略

```
fusion_score = α × speech_score + (1 - α) × face_score
```

## 实验结果

| 模态 | Val EER | Val AUC | Test EER | Test AUC |
|------|---------|---------|----------|----------|
| Speech-only | 6.67% | 0.9900 | 5.33% | 0.9783 |
| Face-only | 4.00% | 0.9925 | 7.33% | 0.9645 |
| **Fusion** | **1.33%** | **0.9979** | **2.67%** | **0.9948** |

**性能提升**: EER ↓50-67%

## License

MIT