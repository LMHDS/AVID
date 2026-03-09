#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Multimodal Speaker Verification Evaluation

评估:
1. Speech-only baseline
2. Face-only baseline
3. Multimodal fusion baseline

输出:
- EER, AUC
- ROC curves
- Score distributions
"""

import os
import csv
import argparse
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import roc_curve, auc

from config import (
    PAIRS_DIR, SPEECH_EMB_DIR, FACE_EMB_DIR, RESULTS_DIR, FUSION_ALPHAS
)
from utils import (
    cosine_similarity, compute_eer, compute_auc,
    plot_roc_curve, plot_score_distribution, print_results
)


def load_pairs(pairs_path):
    """加载验证 pairs"""
    pairs = []
    with open(pairs_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            pairs.append({
                'enrollment_speaker': row['enrollment_speaker'],
                'enrollment_segment': row['enrollment_segment'],
                'verification_speaker': row['verification_speaker'],
                'verification_segment': row['verification_segment'],
                'label': int(row['label'])
            })
    return pairs


def load_embedding_safe(base_dir, speaker, segment):
    """安全加载 embedding，如果不存在返回 None"""
    path = os.path.join(base_dir, speaker, f"{segment}.npy")
    if os.path.exists(path):
        return np.load(path)
    return None


def compute_scores(pairs, speech_emb_dir, face_emb_dir):
    """
    计算所有 pair 的 speech score 和 face score

    Returns:
        results: dict with labels, speech_scores, face_scores
    """
    labels = []
    speech_scores = []
    face_scores = []
    missing_speech = 0
    missing_face = 0

    for pair in tqdm(pairs, desc="Computing scores"):
        label = pair['label']

        # 加载 embeddings
        spk1, seg1 = pair['enrollment_speaker'], pair['enrollment_segment']
        spk2, seg2 = pair['verification_speaker'], pair['verification_segment']

        # Speech embeddings
        emb1_speech = load_embedding_safe(speech_emb_dir, spk1, seg1)
        emb2_speech = load_embedding_safe(speech_emb_dir, spk2, seg2)

        # Face embeddings
        emb1_face = load_embedding_safe(face_emb_dir, spk1, seg1)
        emb2_face = load_embedding_safe(face_emb_dir, spk2, seg2)

        # 检查缺失
        if emb1_speech is None or emb2_speech is None:
            missing_speech += 1
            speech_score = 0.0
        else:
            speech_score = cosine_similarity(emb1_speech, emb2_speech)

        if emb1_face is None or emb2_face is None:
            missing_face += 1
            face_score = 0.0
        else:
            face_score = cosine_similarity(emb1_face, emb2_face)

        labels.append(label)
        speech_scores.append(speech_score)
        face_scores.append(face_score)

    print(f"  Missing speech embeddings: {missing_speech}")
    print(f"  Missing face embeddings: {missing_face}")

    return {
        'labels': np.array(labels),
        'speech_scores': np.array(speech_scores),
        'face_scores': np.array(face_scores)
    }


def evaluate_single_modal(labels, scores, name="Model"):
    """评估单个模态"""
    eer, threshold = compute_eer(labels, scores)
    auc_score = compute_auc(labels, scores)
    fpr, tpr, _ = roc_curve(labels, scores)

    return {
        'eer': eer,
        'auc': auc_score,
        'threshold': threshold,
        'fpr': fpr,
        'tpr': tpr
    }


def evaluate_fusion(labels, speech_scores, face_scores, alpha):
    """
    评估融合分数

    fusion_score = alpha * speech_score + (1 - alpha) * face_score
    """
    fused_scores = alpha * speech_scores + (1 - alpha) * face_scores
    return evaluate_single_modal(labels, fused_scores, f"Fusion (α={alpha})")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, default='test',
                        choices=['train', 'val', 'test'],
                        help='Which split to evaluate')
    parser.add_argument('--speech-emb-dir', type=str, default=SPEECH_EMB_DIR)
    parser.add_argument('--face-emb-dir', type=str, default=FACE_EMB_DIR)
    parser.add_argument('--output-dir', type=str, default=RESULTS_DIR)
    args = parser.parse_args()

    print("=" * 60)
    print("Multimodal Speaker Verification Evaluation")
    print("=" * 60)

    # 加载 pairs
    pairs_path = os.path.join(PAIRS_DIR, f'pairs_{args.split}.csv')
    print(f"\n[1] Loading pairs from: {pairs_path}")

    if not os.path.exists(pairs_path):
        print(f"  Error: Pairs file not found. Run build_pairs.py first.")
        return

    pairs = load_pairs(pairs_path)
    print(f"  Loaded {len(pairs)} pairs")

    n_pos = sum(1 for p in pairs if p['label'] == 1)
    n_neg = sum(1 for p in pairs if p['label'] == 0)
    print(f"  Positive: {n_pos}, Negative: {n_neg}")

    # 计算分数
    print(f"\n[2] Computing similarity scores...")
    results = compute_scores(pairs, args.speech_emb_dir, args.face_emb_dir)

    labels = results['labels']
    speech_scores = results['speech_scores']
    face_scores = results['face_scores']

    # ========== 评估 Speech-only ==========
    print(f"\n[3] Evaluating Speech-only...")
    speech_results = evaluate_single_modal(labels, speech_scores, "Speech")

    # ========== 评估 Face-only ==========
    print(f"\n[4] Evaluating Face-only...")
    face_results = evaluate_single_modal(labels, face_scores, "Face")

    # ========== 评估 Fusion ==========
    print(f"\n[5] Evaluating Fusion...")
    fusion_results = {}

    for alpha in FUSION_ALPHAS:
        result = evaluate_fusion(labels, speech_scores, face_scores, alpha)
        fusion_results[alpha] = result

    # 找最佳 alpha
    best_alpha = min(fusion_results.keys(), key=lambda a: fusion_results[a]['eer'])

    # ========== 打印结果 ==========
    print(f"\n" + "=" * 60)
    print(f"RESULTS ({args.split.upper()} SET)")
    print("=" * 60)

    print("\n--- Single Modality ---")
    print_results("Speech-only", speech_results['eer'], speech_results['auc'])
    print_results("Face-only", face_results['eer'], face_results['auc'])

    print("\n--- Fusion ---")
    for alpha in FUSION_ALPHAS:
        r = fusion_results[alpha]
        print(f"  α={alpha:.1f}: EER = {r['eer']:.2f}%, AUC = {r['auc']:.4f}")

    print(f"\n  Best α = {best_alpha:.1f}")

    # ========== 保存结果 ==========
    os.makedirs(args.output_dir, exist_ok=True)

    # 保存文本结果
    results_txt = os.path.join(args.output_dir, f'results_{args.split}.txt')
    with open(results_txt, 'w') as f:
        f.write(f"Results on {args.split} set\n")
        f.write(f"=" * 40 + "\n\n")
        f.write(f"Total pairs: {len(pairs)}\n")
        f.write(f"Positive: {n_pos}, Negative: {n_neg}\n\n")
        f.write(f"Speech-only: EER = {speech_results['eer']:.2f}%, AUC = {speech_results['auc']:.4f}\n")
        f.write(f"Face-only:   EER = {face_results['eer']:.2f}%, AUC = {face_results['auc']:.4f}\n\n")
        f.write(f"Fusion:\n")
        for alpha in FUSION_ALPHAS:
            r = fusion_results[alpha]
            f.write(f"  α={alpha:.1f}: EER = {r['eer']:.2f}%, AUC = {r['auc']:.4f}\n")
        f.write(f"\nBest α = {best_alpha:.1f}\n")
    print(f"\nSaved results to: {results_txt}")

    # 绘制 ROC 曲线
    roc_data = {
        'Speech': speech_results,
        'Face': face_results,
        'Fused': fusion_results[best_alpha]
    }
    plot_roc_curve(roc_data, os.path.join(args.output_dir, f'roc_curve_{args.split}.png'))

    # 绘制分数分布
    plot_score_distribution(
        labels, speech_scores,
        os.path.join(args.output_dir, f'speech_score_dist_{args.split}.png'),
        "Speech Score Distribution"
    )
    plot_score_distribution(
        labels, face_scores,
        os.path.join(args.output_dir, f'face_score_dist_{args.split}.png'),
        "Face Score Distribution"
    )

    # 保存分数到文件
    scores_path = os.path.join(args.output_dir, f'scores_{args.split}.npz')
    np.savez(scores_path,
             labels=labels,
             speech_scores=speech_scores,
             face_scores=face_scores)
    print(f"Saved scores to: {scores_path}")

    print("\n" + "=" * 60)
    print("Evaluation complete!")
    print("=" * 60)


if __name__ == '__main__':
    main()