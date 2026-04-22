# AVID-Fusion: Robust Multimodal Video Identity Verification with Audio-Visual Consistency Gating

A Quality-Guided Mixture-of-Experts (MoE) framework for multimodal speaker verification, featuring a two-layer defense architecture with Audio-Visual (AV) consistency gating for DeepFake detection.

## Overview

This project implements a robust multimodal identity verification system that:

1. **Fuses Face and Voice modalities** using a quality-adaptive MoE framework
2. **Detects manipulated videos** via AV consistency (lip-sync) analysis
3. **Provides security guarantees** against Cross-Segment Splicing attacks where both Face and Voice belong to the same person

### Key Contributions

- **Quality-Guided MoE Fusion**: Dynamically adjusts expert weights based on embedding quality signals
- **AV Consistency Defense**: Two-layer architecture (AV rejection + MoE fusion) for DeepFake protection
- **Cross-Segment Splicing Attack Validation**: Novel attack scenario proving AV's unique value

## Project Structure

```
AVID/
├── config.py                         # Configuration parameters
├── utils.py                          # Utilities (EER, AUC, metrics)
├── build_pairs.py                    # Build verification pairs
├── extract_speech_embeddings.py      # Extract speaker embeddings
├── extract_face_embeddings.py        # Extract face embeddings
├── extract_syncnet_scores.py         # Extract AV consistency scores
├── moe_fusion.py                     # MoE fusion core implementation
├── run_avid_fusion_final.py          # Complete AVID-Fusion experiment
├── run_cross_segment_splicing_attack.py  # Attack validation experiment
├── presentation_slides.md            # Presentation documentation
└── README.md
```

## Dependencies

```bash
pip install torch torchaudio speechbrain insightface onnxruntime opencv-python \
            numpy scipy scikit-learn matplotlib tqdm
```

## Dataset

### VoxCeleb2 Subset (100 Speakers)

| Item | Details |
|------|---------|
| **Total Speakers** | 100 |
| **Train Speakers** | 70 (disjoint from test) |
| **Val Speakers** | 10 |
| **Test Speakers** | 20 |
| **Segments per Speaker** | ≤50 (balanced) |
| **Audio Format** | 16kHz mono FLAC |
| **Video Format** | 112×112 face crops |

### Speaker-Level Split

The dataset is split at the **speaker level**, ensuring:
- Test speakers are **never seen during training** (open-set verification)
- No segment overlap between train/val/test sets

```
speaker_split.txt:
  Train: id00070, id00069, ... (70 speakers)
  Val:   id00012, id00169, ... (10 speakers)
  Test:  id00098, id00053, ... (20 speakers)
```

### Data Directory Structure

```
data/
├── manifest.csv                      # Segment metadata
├── audio/{speaker_id}/{video_id}/{segment}.flac
├── faces/{speaker_id}/{video_id}/{segment}.mp4
└── lips/{speaker_id}/{video_id}/{segment}.mp4
```

## Pretrained Models

| Modality | Model | Embedding Dim | Training Data |
|----------|-------|---------------|---------------|
| **Speech** | SpeechBrain ECAPA-TDNN (`spkrec-ecapa-voxceleb`) | 192 | VoxCeleb |
| **Face** | InsightFace ArcFace (`w600k_r50`) | 512 | WebFace600K |
| **AV Consistency** | SyncNet (lip-sync detection) | Score only | LRS2 |

All models are **frozen during fusion training** - only the MoE gating network is trained.

## Usage

### 1. Data Preprocessing

```bash
# Preprocess VoxCeleb2 (requires original VoxCeleb2 data)
python preprocess_vox2_multimodal.py \
    --vid-dir /path/to/voxceleb2/mp4 \
    --aud-dir /path/to/voxceleb2/audio \
    --output-dir /path/to/output \
    --speaker-list vox_subset_100.id \
    --max-segments-per-speaker 50
```

### 2. Extract Embeddings

```bash
cd AVID

# Build verification pairs
python build_pairs.py

# Extract embeddings (models will be downloaded automatically)
python extract_speech_embeddings.py
python extract_face_embeddings.py
python extract_syncnet_scores.py
```

### 3. Run MoE Fusion

```bash
# Train and evaluate MoE fusion
python moe_fusion.py --epochs 50

# Run complete AVID-Fusion experiment with AV defense
python run_avid_fusion_final.py

# Run Cross-Segment Splicing Attack validation
python run_cross_segment_splicing_attack.py
```

## Fusion Architecture

### Two-Layer Defense

```
Layer 1: AV Consistency Check
    └── If AV score < threshold → Hard rejection (security layer)
    
Layer 2: MoE Fusion
    ├── FaceExpert: sim_f → score_f
    ├── VoiceExpert: sim_s → score_s
    ├── MultimodalExpert: [sim_f, sim_s] → score_m
    └── Gating Network: [q_f, q_s, sim_f, sim_s] → [w_f, w_s, w_m]
    
    Final Score = w_f × score_f + w_s × score_s + w_m × score_m
```

### Quality Signals

Quality is derived from embedding norms (no additional models needed):

```python
q_f = min(||e_f1||, ||e_f2||)  # Face quality
q_s = min(||e_s1||, ||e_s2||)  # Voice quality
```

### Two-Stage Training

1. **Stage 1**: Train expert networks with fixed equal weights
2. **Stage 2**: Train gating network with frozen experts

## Results

### Normal Verification Performance

| Method | EER (%) | AUC |
|--------|---------|-----|
| Speech Only | 7.67 | 0.9718 |
| Face Only | 12.00 | 0.9508 |
| Weighted (α=0.7) | 4.50 | 0.9899 |
| MoE | 7.67 | 0.9718 |
| AVID-Fusion | - | - |

### Cross-Segment Splicing Attack (Key Finding)

**Attack Construction:**
```
enrollment:  Speaker A's video segment_1 (Face_1 + Voice_1)
verification: Speaker A's Face_1 + Speaker A's Voice_2 (spliced)
              ↑ Face same person, Voice same person, but AV mismatch!
```

**Attack Features:**
| Feature | Value | Interpretation |
|---------|-------|----------------|
| sim_f | 1.00 | Same face segment = perfect match |
| sim_s | 0.48 | Same person's voice = high score |
| AV | 0.12 | Audio-video mismatch ← **KEY** |

**Defense Results (100 Attack Samples):**

| Method | Accept Rate | Can Detect? |
|--------|-------------|-------------|
| Speech Only | 50% | ✗ Voice is same person |
| Face Only | 100% | ✗ Face is same segment (perfect match) |
| Weighted | 84% | ✗ Both scores high |
| MoE | 87% | ✗ Fusion gives high score |
| **AVID-Fusion** | **0%** | **✓ AV rejects ALL 100 attacks** |

### Key Finding

> **AV Consistency is the ONLY defense against Cross-Segment Splicing attacks** when both Face and Voice belong to the same person but from mismatched segments.

## Why AV Doesn't Help on Normal Data

On normal verification pairs:
- Positive pairs: Face and Voice are internally consistent (same video)
- Negative pairs: Face and Voice are also internally consistent (different videos, but each video has matching audio)

AV measures **internal consistency**, not **identity matching**. Therefore:
- AV scores are similar for both positive and negative pairs (~0.33)
- AV cannot distinguish identity, but can detect **manipulation**

## License

MIT

## References

- SpeechBrain: https://speechbrain.github.io/
- InsightFace: https://github.com/deepinsight/insightface
- SyncNet: https://github.com/joonson/syncnet_python
- VoxCeleb2: https://www.robots.ox.ac.uk/~vgg/data/voxceleb/