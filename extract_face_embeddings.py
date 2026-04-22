#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
提取 Face Embeddings

使用 InsightFace 的 pretrained model:
- buffalo_l (ArcFace)

策略:
- 视频已经是预裁剪的 112x112 人脸
- 从每个视频均匀采样 K 帧
- 直接用 recognition 模型提取 embedding
- 取平均作为该 segment 的 embedding

输出:
- embeddings/face/{speaker_id}/{segment_id}.npy
"""

import os
import csv
import argparse
from tqdm import tqdm
import numpy as np
import cv2

# InsightFace - 直接使用 recognition 模型
from insightface.model_zoo import get_model

from config import MANIFEST_PATH, FACE_EMB_DIR, FACE_NUM_FRAMES

# Recognition 模型路径
REC_MODEL_PATH = '/root/.insightface/models/buffalo_l/w600k_r50.onnx'


def extract_face_embedding_from_video(video_path, rec_model, num_frames=8, data_root=None):
    """
    从视频中提取 face embedding

    Args:
        video_path: 视频相对路径
        rec_model: InsightFace recognition 模型
        num_frames: 采样帧数
        data_root: 数据根目录

    Returns:
        embedding: numpy array (512,)
    """
    full_path = os.path.join(data_root, video_path) if data_root else video_path

    if not os.path.exists(full_path):
        return None

    try:
        # 使用 cv2 读取视频
        cap = cv2.VideoCapture(full_path)
        if not cap.isOpened():
            return None

        # 获取总帧数
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            return None

        # 均匀采样帧
        indices = np.linspace(0, total_frames - 1, min(num_frames, total_frames), dtype=int)

        embeddings = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()

            if not ret:
                continue

            # frame 已经是 112x112 BGR 格式的预裁剪人脸
            # 直接提取 embedding
            emb = rec_model.get_feat([frame])
            embeddings.append(emb.squeeze())

        cap.release()

        if len(embeddings) == 0:
            return None

        # 平均
        return np.mean(embeddings, axis=0)

    except Exception as e:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--num-frames', type=int, default=FACE_NUM_FRAMES,
                        help='Number of frames to sample per video')
    parser.add_argument('--data-root', type=str, default='/root/autodl-tmp/vox2_preprocessed_100',
                        help='Data root directory')
    parser.add_argument('--output-dir', type=str, default=FACE_EMB_DIR,
                        help='Output directory for embeddings')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of segments (for testing)')
    args = parser.parse_args()

    print("=" * 50)
    print("Extracting Face Embeddings")
    print("=" * 50)

    # 加载 Recognition 模型 (直接用于预裁剪的人脸)
    print(f"\n[1] Loading InsightFace recognition model...")
    rec_model = get_model(
        REC_MODEL_PATH,
        providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
    )
    print(f"  Model loaded successfully")
    print(f"  Embedding dimension: 512")

    # 加载 manifest
    print(f"\n[2] Loading manifest...")
    segments = []
    with open(MANIFEST_PATH, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            segments.append({
                'speaker_id': row['speaker_id'],
                'segment_id': row['segment_id'],
                'face_path': row['face_path']
            })

    print(f"  Found {len(segments)} segments")

    if args.limit:
        segments = segments[:args.limit]
        print(f"  Limited to {args.limit} segments")

    # 提取 embeddings
    print(f"\n[3] Extracting embeddings (sampling {args.num_frames} frames per video)...")
    success = 0
    failed = 0

    for seg in tqdm(segments, desc="Processing"):
        speaker_id = seg['speaker_id']
        segment_id = seg['segment_id']
        face_path = seg['face_path']

        # 输出路径
        output_dir = os.path.join(args.output_dir, speaker_id)
        output_path = os.path.join(output_dir, f"{segment_id}.npy")

        # 跳过已存在的
        if os.path.exists(output_path):
            success += 1
            continue

        # 提取 embedding
        embedding = extract_face_embedding_from_video(
            face_path, rec_model, args.num_frames, args.data_root
        )

        if embedding is not None:
            os.makedirs(output_dir, exist_ok=True)
            np.save(output_path, embedding)
            success += 1
        else:
            failed += 1

    print(f"\n  Success: {success}")
    print(f"  Failed:  {failed}")

    print("\n" + "=" * 50)
    print("Done!")
    print(f"Embeddings saved to: {args.output_dir}")
    print("=" * 50)


if __name__ == '__main__':
    main()