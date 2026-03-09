"""
Utility functions for verification
"""

import numpy as np
from sklearn.metrics import roc_curve, auc
from scipy.optimize import brentq
from scipy.interpolate import interp1d
import matplotlib.pyplot as plt


def cosine_similarity(a, b):
    """计算两个向量的余弦相似度"""
    a = np.asarray(a).flatten()
    b = np.asarray(b).flatten()
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8)


def compute_eer(labels, scores):
    """
    计算 Equal Error Rate (EER)

    Args:
        labels: 真实标签 (1=正样本, 0=负样本)
        scores: 预测分数

    Returns:
        eer: Equal Error Rate (百分比)
        threshold: EER 对应的阈值
    """
    fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)

    # EER: FPR = 1 - TPR 的点
    eer = brentq(lambda x: 1.0 - x - interp1d(fpr, tpr)(x), 0.0, 1.0)
    eer_threshold = interp1d(fpr, thresholds)(eer)

    return eer * 100, eer_threshold


def compute_auc(labels, scores):
    """
    计算 ROC-AUC

    Args:
        labels: 真实标签
        scores: 预测分数

    Returns:
        auc_score: AUC 值
    """
    fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
    return auc(fpr, tpr)


def plot_roc_curve(results_dict, save_path):
    """
    绘制 ROC 曲线

    Args:
        results_dict: {
            'Speech': {'fpr': [], 'tpr': [], 'auc': 0.0},
            'Face': {...},
            'Fused': {...}
        }
        save_path: 保存路径
    """
    plt.figure(figsize=(8, 6))

    colors = {'Speech': 'blue', 'Face': 'green', 'Fused': 'red'}

    for name, data in results_dict.items():
        plt.plot(data['fpr'], data['tpr'],
                 color=colors.get(name, 'black'),
                 label=f"{name} (AUC = {data['auc']:.4f})",
                 linewidth=2)

    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve - Speaker Verification')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"ROC curve saved to {save_path}")


def plot_score_distribution(labels, scores, save_path, title="Score Distribution"):
    """
    绘制分数分布直方图

    Args:
        labels: 真实标签
        scores: 预测分数
        save_path: 保存路径
        title: 图标题
    """
    labels = np.array(labels)
    scores = np.array(scores)

    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.hist(pos_scores, bins=50, alpha=0.7, label=f'Positive (n={len(pos_scores)})', color='green')
    plt.hist(neg_scores, bins=50, alpha=0.7, label=f'Negative (n={len(neg_scores)})', color='red')
    plt.xlabel('Score')
    plt.ylabel('Count')
    plt.title(title)
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.hist(pos_scores, bins=50, alpha=0.7, label='Positive', color='green', density=True)
    plt.hist(neg_scores, bins=50, alpha=0.7, label='Negative', color='red', density=True)
    plt.xlabel('Score')
    plt.ylabel('Density')
    plt.title(f'{title} (Normalized)')
    plt.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Score distribution saved to {save_path}")


def print_results(name, eer, auc_score):
    """打印评估结果"""
    print(f"  {name:15s}: EER = {eer:.2f}%, AUC = {auc_score:.4f}")


def load_embedding(npy_path):
    """加载 embedding"""
    return np.load(npy_path)


def save_embedding(embedding, npy_path):
    """保存 embedding"""
    import os
    os.makedirs(os.path.dirname(npy_path), exist_ok=True)
    np.save(npy_path, embedding)