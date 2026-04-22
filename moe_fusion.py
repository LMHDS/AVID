#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Quality-Guided Mixture-of-Experts (MoE) Fusion

三个Expert:
- FaceExpert:      只用人脸相似度
- VoiceExpert:     只用声纹相似度
- MultimodalExpert: 人脸 + 声纹相似度

Gating Network:
- 输入: [q_f, q_s, c, sim_f, sim_s]  (5个标量)
- 输出: [w_face, w_voice, w_multi]    (3个权重, 加和为1)

Quality特征:
- q_f = ||e_f|| (人脸embedding归一化之前的范数)
- q_s = ||e_s|| (声纹embedding归一化之前的范数)
- c   = AV consistency score (暂时用mock值=1.0)

用法:
    python moe_fusion.py --split test
    python moe_fusion.py --split val
"""

import os
import csv
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc

from config import (
    PAIRS_DIR, SPEECH_EMB_DIR, FACE_EMB_DIR, RESULTS_DIR, EMBEDDING_DIR
)
from utils import cosine_similarity, compute_eer, compute_auc, plot_roc_curve, plot_score_distribution


# ========== Expert Networks ==========

class FaceExpert(nn.Module):
    """只用人脸相似度的Expert"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, sim_f):
        x = sim_f.unsqueeze(-1)
        return self.net(x).squeeze(-1)


class VoiceExpert(nn.Module):
    """只用声纹相似度的Expert"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, sim_s):
        x = sim_s.unsqueeze(-1)
        return self.net(x).squeeze(-1)


class MultimodalExpert(nn.Module):
    """同时用人脸 + 声纹相似度的Expert"""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )

    def forward(self, sim_f, sim_s):
        x = torch.stack([sim_f, sim_s], dim=-1)
        return self.net(x).squeeze(-1)


# ========== Gating Network ==========

class GatingNetwork(nn.Module):
    """
    根据质量信号决定每个Expert的权重
    输入: [q_f, q_s, c, sim_f, sim_s]  5个标量
    输出: [w_face, w_voice, w_multi]    3个权重
    """
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 3),
            nn.Softmax(dim=-1)
        )

    def forward(self, q_f, q_s, c, sim_f, sim_s):
        x = torch.stack([q_f, q_s, c, sim_f, sim_s], dim=-1)
        return self.net(x)


# ========== 完整MoE模块 ==========

class MoEFusion(nn.Module):
    """Quality-Guided MoE Fusion"""
    def __init__(self, av_gate_threshold=0.3, train_with_gate=False):
        super().__init__()
        self.face_expert = FaceExpert()
        self.voice_expert = VoiceExpert()
        self.multimodal_expert = MultimodalExpert()
        self.gating = GatingNetwork()
        self.av_gate_threshold = av_gate_threshold
        self.train_with_gate = train_with_gate  # 训练时是否使用gate

    def forward(self, sim_f, sim_s, q_f, q_s, c):
        # 三个Expert各自打分
        s_face = self.face_expert(sim_f)
        s_voice = self.voice_expert(sim_s)
        s_multi = self.multimodal_expert(sim_f, sim_s)

        # 训练时使用固定权重，让Expert先学好
        if self.training and not self.train_with_gate:
            # 固定权重: 均分给三个expert
            w_face = torch.ones_like(s_face) * 0.33
            w_voice = torch.ones_like(s_voice) * 0.33
            w_multi = torch.ones_like(s_multi) * 0.34
        else:
            # 推理时使用Gate动态分配权重
            weights = self.gating(q_f, q_s, c, sim_f, sim_s)
            w_face = weights[:, 0]
            w_voice = weights[:, 1]
            w_multi = weights[:, 2]

        # 加权求和
        final_score = w_face * s_face + w_voice * s_voice + w_multi * s_multi

        return final_score


# ========== Dataset ==========

class VerificationDataset(Dataset):
    """加载verification pairs和对应的embeddings"""
    def __init__(self, pairs_path, speech_emb_dir, face_emb_dir, syncnet_dir=None, av_score=1.0):
        self.samples = []
        self.syncnet_dir = syncnet_dir
        self.default_av_score = av_score

        pairs = []
        with open(pairs_path, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                pairs.append(row)

        print(f"  Processing {len(pairs)} pairs...")
        skipped = 0

        for pair in tqdm(pairs, desc="Loading embeddings"):
            spk1 = pair['enrollment_speaker']
            seg1 = pair['enrollment_segment']
            spk2 = pair['verification_speaker']
            seg2 = pair['verification_segment']
            label = int(pair['label'])

            # 加载embeddings
            e_f1 = self._load_emb(face_emb_dir, spk1, seg1)
            e_f2 = self._load_emb(face_emb_dir, spk2, seg2)
            e_s1 = self._load_emb(speech_emb_dir, spk1, seg1)
            e_s2 = self._load_emb(speech_emb_dir, spk2, seg2)

            if any(e is None for e in [e_f1, e_f2, e_s1, e_s2]):
                skipped += 1
                continue

            # 计算相似度
            sim_f = cosine_similarity(e_f1, e_f2)
            sim_s = cosine_similarity(e_s1, e_s2)

            # 质量分 = embedding范数
            q_f = float(np.linalg.norm(e_f1))
            q_s = float(np.linalg.norm(e_s1))

            # AV consistency (SyncNet)
            c = self._load_sync_score(spk1, seg1)

            self.samples.append({
                'sim_f': float(sim_f),
                'sim_s': float(sim_s),
                'q_f': q_f,
                'q_s': q_s,
                'c': c,
                'label': float(label)
            })

        print(f"  Loaded {len(self.samples)} samples, skipped {skipped}")

    def _load_emb(self, base_dir, speaker, segment):
        path = os.path.join(base_dir, speaker, f"{segment}.npy")
        if os.path.exists(path):
            return np.load(path)
        return None

    def _load_sync_score(self, speaker, segment):
        """加载 SyncNet 分数"""
        if self.syncnet_dir is None:
            return self.default_av_score

        path = os.path.join(self.syncnet_dir, speaker, f"{segment}.npy")
        if os.path.exists(path):
            data = np.load(path)
            # data = [min_dist, confidence, sync_score]
            return float(data[2])  # sync_score (0-1)
        return self.default_av_score

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        return {
            'sim_f': torch.tensor(s['sim_f'], dtype=torch.float32),
            'sim_s': torch.tensor(s['sim_s'], dtype=torch.float32),
            'q_f': torch.tensor(s['q_f'], dtype=torch.float32),
            'q_s': torch.tensor(s['q_s'], dtype=torch.float32),
            'c': torch.tensor(s['c'], dtype=torch.float32),
            'label': torch.tensor(s['label'], dtype=torch.float32),
        }


# ========== 训练 ==========

def normalize_features(dataset):
    """对q_f和q_s做归一化"""
    q_f_vals = np.array([s['q_f'] for s in dataset.samples])
    q_s_vals = np.array([s['q_s'] for s in dataset.samples])

    q_f_mean, q_f_std = q_f_vals.mean(), q_f_vals.std() + 1e-8
    q_s_mean, q_s_std = q_s_vals.mean(), q_s_vals.std() + 1e-8

    for s in dataset.samples:
        s['q_f'] = (s['q_f'] - q_f_mean) / q_f_std
        s['q_s'] = (s['q_s'] - q_s_mean) / q_s_std

    return q_f_mean, q_f_std, q_s_mean, q_s_std


def apply_normalization(dataset, q_f_mean, q_f_std, q_s_mean, q_s_std):
    """对val/test set应用训练集的归一化参数"""
    for s in dataset.samples:
        s['q_f'] = (s['q_f'] - q_f_mean) / q_f_std
        s['q_s'] = (s['q_s'] - q_s_mean) / q_s_std


def train_moe(model, train_loader, val_loader, num_epochs=50, lr=1e-3, device='cpu'):
    """训练MoE模型"""
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCELoss()

    best_val_eer = 100.0
    best_state = None
    history = {'train_loss': [], 'val_eer': []}

    print(f"\nTraining MoE for {num_epochs} epochs...")

    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for batch in train_loader:
            sim_f = batch['sim_f'].to(device)
            sim_s = batch['sim_s'].to(device)
            q_f = batch['q_f'].to(device)
            q_s = batch['q_s'].to(device)
            c = batch['c'].to(device)
            label = batch['label'].to(device)

            optimizer.zero_grad()
            pred = model(sim_f, sim_s, q_f, q_s, c)
            loss = criterion(pred, label)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        val_eer, _ = evaluate_moe(model, val_loader, device)

        history['train_loss'].append(avg_loss)
        history['val_eer'].append(val_eer)

        if val_eer < best_val_eer:
            best_val_eer = val_eer
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

        if (epoch + 1) % 10 == 0:
            print(f"  Epoch {epoch+1:3d}/{num_epochs}: loss={avg_loss:.4f}, val_EER={val_eer:.2f}%")

    print(f"\n  Best Val EER: {best_val_eer:.2f}%")
    model.load_state_dict(best_state)
    return history


def evaluate_moe(model, loader, device='cpu'):
    """评估MoE"""
    model.eval()
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            sim_f = batch['sim_f'].to(device)
            sim_s = batch['sim_s'].to(device)
            q_f = batch['q_f'].to(device)
            q_s = batch['q_s'].to(device)
            c = batch['c'].to(device)
            label = batch['label']

            scores = model(sim_f, sim_s, q_f, q_s, c)
            all_scores.extend(scores.cpu().numpy().tolist())
            all_labels.extend(label.numpy().tolist())

    all_scores = np.array(all_scores)
    all_labels = np.array(all_labels)

    eer, threshold = compute_eer(all_labels, all_scores)
    return eer, (all_scores, all_labels)


# ========== 主程序 ==========

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', type=str, default='test',
                        choices=['val', 'test'])
    parser.add_argument('--speech-emb-dir', type=str, default=SPEECH_EMB_DIR)
    parser.add_argument('--face-emb-dir', type=str, default=FACE_EMB_DIR)
    parser.add_argument('--syncnet-dir', type=str, default=None,
                        help='SyncNet scores directory (if available)')
    parser.add_argument('--output-dir', type=str, default=RESULTS_DIR)
    parser.add_argument('--epochs', type=int, default=50)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--av-score', type=float, default=1.0,
                        help='Default AV score when SyncNet not available')
    args = parser.parse_args()

    # 自动检测 SyncNet scores
    syncnet_dir = args.syncnet_dir
    if syncnet_dir is None:
        default_syncnet_dir = os.path.join(EMBEDDING_DIR, 'syncnet')
        if os.path.exists(default_syncnet_dir):
            syncnet_dir = default_syncnet_dir
            print(f"Auto-detected SyncNet scores at: {syncnet_dir}")

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    os.makedirs(args.output_dir, exist_ok=True)

    # 加载数据
    print("\n[1] Loading datasets...")

    print("  Train set:")
    train_dataset = VerificationDataset(
        os.path.join(PAIRS_DIR, 'pairs_train.csv'),
        args.speech_emb_dir, args.face_emb_dir, syncnet_dir, args.av_score
    )

    print("  Val set:")
    val_dataset = VerificationDataset(
        os.path.join(PAIRS_DIR, 'pairs_val.csv'),
        args.speech_emb_dir, args.face_emb_dir, syncnet_dir, args.av_score
    )

    print(f"  {args.split.capitalize()} set:")
    test_dataset = VerificationDataset(
        os.path.join(PAIRS_DIR, f'pairs_{args.split}.csv'),
        args.speech_emb_dir, args.face_emb_dir, syncnet_dir, args.av_score
    )

    # 归一化
    q_f_mean, q_f_std, q_s_mean, q_s_std = normalize_features(train_dataset)
    apply_normalization(val_dataset, q_f_mean, q_f_std, q_s_mean, q_s_std)
    apply_normalization(test_dataset, q_f_mean, q_f_std, q_s_mean, q_s_std)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False)

    # 训练MoE
    print("\n[2] Training MoE...")
    model = MoEFusion().to(device)
    history = train_moe(model, train_loader, val_loader,
                        num_epochs=args.epochs, lr=args.lr, device=device)

    # 评估
    print(f"\n[3] Evaluating on {args.split} set...")
    test_eer, (test_scores, test_labels) = evaluate_moe(model, test_loader, device)
    test_auc = compute_auc(test_labels, test_scores)

    val_eer, (val_scores, val_labels) = evaluate_moe(model, val_loader, device)
    val_auc = compute_auc(val_labels, val_scores)

    # 打印结果
    print("\n" + "=" * 60)
    print("MoE RESULTS")
    print("=" * 60)
    print(f"  MoE Val:  EER = {val_eer:.2f}%, AUC = {val_auc:.4f}")
    print(f"  MoE {args.split.capitalize()}: EER = {test_eer:.2f}%, AUC = {test_auc:.4f}")

    # 保存结果
    results_path = os.path.join(args.output_dir, f'moe_results_{args.split}.txt')
    with open(results_path, 'w') as f:
        f.write("Quality-Guided MoE Fusion Results\n")
        f.write("=" * 40 + "\n\n")
        f.write(f"Val:  EER = {val_eer:.2f}%, AUC = {val_auc:.4f}\n")
        f.write(f"{args.split.capitalize()}: EER = {test_eer:.2f}%, AUC = {test_auc:.4f}\n")
    print(f"\nResults saved to: {results_path}")

    # ROC曲线
    fpr, tpr, _ = roc_curve(test_labels, test_scores)
    roc_data = {'MoE': {'fpr': fpr, 'tpr': tpr, 'auc': test_auc}}
    plot_roc_curve(roc_data, os.path.join(args.output_dir, f'moe_roc_{args.split}.png'))

    # Score分布
    plot_score_distribution(
        test_labels, test_scores,
        os.path.join(args.output_dir, f'moe_score_dist_{args.split}.png'),
        "MoE Score Distribution"
    )

    # 训练曲线
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_loss'])
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.plot(history['val_eer'])
    plt.xlabel('Epoch')
    plt.ylabel('Val EER (%)')
    plt.title('Validation EER')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, 'moe_training_curve.png'), dpi=150)
    plt.close()

    # 保存模型
    model_path = os.path.join(args.output_dir, 'moe_model.pt')
    torch.save(model.state_dict(), model_path)
    print(f"Model saved to: {model_path}")

    print("\n" + "=" * 60)
    print("Done!")
    print("=" * 60)


if __name__ == '__main__':
    main()