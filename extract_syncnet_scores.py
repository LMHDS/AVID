#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用 SyncNet 提取 AV Consistency Score

输入: lips/*.mp4 和 audio/*.flac
输出: embeddings/syncnet/{speaker}/{segment}.npy

用法:
    cd /root/autodl-tmp/AVID
    python extract_syncnet_scores.py
"""

import os
import csv
import sys
import math
import numpy as np
import torch
import cv2
import soundfile as sf
import python_speech_features
from tqdm import tqdm

# 添加 SyncNet 路径
sys.path.insert(0, '/root/autodl-tmp/syncnet_python')
from SyncNetModel import S

# 配置
SYNCNET_MODEL_PATH = '/root/autodl-tmp/syncnet_python/data/syncnet_v2.model'
DATA_ROOT = '/root/autodl-tmp/vox2_preprocessed_100'
MANIFEST_PATH = os.path.join(DATA_ROOT, 'manifest.csv')
OUTPUT_DIR = '/root/autodl-tmp/AVID/embeddings/syncnet'

# SyncNet 参数
BATCH_SIZE = 20
VSHIFT = 10  # 偏移搜索范围


class SyncNetExtractor:
    """SyncNet 特征提取器"""

    def __init__(self, model_path, device=None):
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")

        # 加载模型
        self.model = S(num_layers_in_fc_layers=1024).to(self.device)
        self.load_parameters(model_path)
        self.model.eval()
        print(f"Model loaded from {model_path}")

    def load_parameters(self, path):
        loaded_state = torch.load(path, map_location=self.device, weights_only=True)
        self_state = self.model.state_dict()
        for name, param in loaded_state.items():
            self_state[name].copy_(param)

    def extract_features(self, lip_video_path, audio_path):
        """
        从嘴唇视频和音频提取 embedding

        Returns:
            lip_feat: 嘴唇 embedding (N, 1024)
            aud_feat: 音频 embedding (N, 1024)
            min_dist: 最小距离 (同步分数)
            confidence: 置信度
        """
        # 加载视频帧
        cap = cv2.VideoCapture(lip_video_path)
        images = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            # Resize to 224x224 for SyncNet compatibility (96x96 is too small)
            frame = cv2.resize(frame, (224, 224))
            images.append(frame)
        cap.release()

        if len(images) < 5:
            return None, None, None, None

        # 视频预处理 (SyncNet 格式)
        im = np.stack(images, axis=3)
        im = np.expand_dims(im, axis=0)
        im = np.transpose(im, (0, 3, 4, 1, 2))
        imtv = torch.from_numpy(im.astype(float)).float()

        # 加载音频 (直接读 FLAC，不转换)
        import soundfile as sf
        audio, sample_rate = sf.read(audio_path)

        # 如果是多通道，取平均
        if len(audio.shape) > 1:
            audio = np.mean(audio, axis=1)

        # 确保是 16kHz
        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            sample_rate = 16000

        # 提取 MFCC
        mfcc = zip(*python_speech_features.mfcc(audio, sample_rate))
        mfcc = np.stack([np.array(i) for i in mfcc])
        cc = np.expand_dims(np.expand_dims(mfcc, axis=0), axis=0)
        cct = torch.from_numpy(cc.astype(float)).float()

        # 检查长度
        min_length = min(len(images), math.floor(len(audio) / 640))
        lastframe = min_length - 5

        if lastframe < 1:
            return None, None, None, None

        # 提取特征
        im_feat = []
        cc_feat = []

        with torch.no_grad():
            for i in range(0, lastframe, BATCH_SIZE):
                # 视频特征
                im_batch = [imtv[:, :, vframe:vframe+5, :, :]
                           for vframe in range(i, min(lastframe, i+BATCH_SIZE))]
                if len(im_batch) == 0:
                    continue
                im_in = torch.cat(im_batch, 0)
                im_out = self.model.forward_lip(im_in.to(self.device))
                im_feat.append(im_out.data.cpu())

                # 音频特征
                cc_batch = [cct[:, :, :, vframe*4:vframe*4+20]
                           for vframe in range(i, min(lastframe, i+BATCH_SIZE))]
                cc_in = torch.cat(cc_batch, 0)
                cc_out = self.model.forward_aud(cc_in.to(self.device))
                cc_feat.append(cc_out.data.cpu())

        if len(im_feat) == 0 or len(cc_feat) == 0:
            return None, None, None, None

        im_feat = torch.cat(im_feat, 0)
        cc_feat = torch.cat(cc_feat, 0)

        # 计算同步分数 (距离)
        dists = self.calc_pdist(im_feat, cc_feat, vshift=VSHIFT)
        mdist = torch.mean(torch.stack(dists, 1), 1)
        minval, minidx = torch.min(mdist, 0)

        # 置信度: 中位数距离 - 最小距离
        confidence = torch.median(mdist) - minval

        # offset = VSHIFT - minidx (但我们主要关心同步程度)
        offset = VSHIFT - minidx.item()

        return im_feat, cc_feat, minval.item(), confidence.item()

    def calc_pdist(self, feat1, feat2, vshift=10):
        """计算成对距离"""
        win_size = vshift * 2 + 1
        feat2p = torch.nn.functional.pad(feat2, (0, 0, vshift, vshift))

        dists = []
        for i in range(0, len(feat1)):
            dists.append(torch.nn.functional.pairwise_distance(
                feat1[[i], :].repeat(win_size, 1),
                feat2p[i:i+win_size, :]
            ))
        return dists


def main():
    print("=" * 50)
    print("Extracting SyncNet Scores")
    print("=" * 50)

    # 检查数据是否已预处理完成
    if not os.path.exists(MANIFEST_PATH):
        print(f"Error: Manifest not found at {MANIFEST_PATH}")
        print("Please wait for preprocessing to complete.")
        return

    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 加载 SyncNet
    print("\n[1] Loading SyncNet model...")
    extractor = SyncNetExtractor(SYNCNET_MODEL_PATH)

    # 加载 manifest
    print("\n[2] Loading manifest...")
    segments = []
    with open(MANIFEST_PATH, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            segments.append({
                'speaker': row['speaker_id'],
                'segment': row['segment_id'],
                'lip_path': row['lip_path'],
                'audio_path': row['audio_path'],
            })
    print(f"  Found {len(segments)} segments")

    # 提取 sync scores
    print("\n[3] Extracting sync scores...")
    success = 0
    failed = 0

    for seg in tqdm(segments, desc="Processing"):
        speaker = seg['speaker']
        segment = seg['segment']

        lip_path = os.path.join(DATA_ROOT, seg['lip_path'])
        audio_path = os.path.join(DATA_ROOT, seg['audio_path'])

        # 检查文件存在
        if not os.path.exists(lip_path) or not os.path.exists(audio_path):
            failed += 1
            continue

        # 跳过已存在的
        output_path = os.path.join(OUTPUT_DIR, speaker, f"{segment}.npy")
        if os.path.exists(output_path):
            success += 1
            continue

        try:
            _, _, min_dist, confidence = extractor.extract_features(lip_path, audio_path)

            if min_dist is None:
                failed += 1
                continue

            # 保存: [min_dist, confidence, sync_score]
            # sync_score: 距离越小越好，转换为 0-1 的分数
            # 假设 min_dist 范围: 5-15, 转换公式
            sync_score = 1.0 - min(min_dist / 15.0, 1.0)

            result = np.array([min_dist, confidence, sync_score])

            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            np.save(output_path, result)
            success += 1

        except Exception as e:
            failed += 1
            continue

    print(f"\n  Success: {success}")
    print(f"  Failed: {failed}")
    print(f"\nSaved to: {OUTPUT_DIR}")
    print("=" * 50)


if __name__ == '__main__':
    main()