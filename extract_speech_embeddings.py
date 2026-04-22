#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
提取 Speech Embeddings

使用 SpeechBrain 的 pretrained speaker verification model:
- speechbrain/spkrec-ecapa-voxceleb

输出:
- embeddings/speech/{speaker_id}/{segment_id}.npy
"""

import os
import csv
import argparse
from tqdm import tqdm
import numpy as np

import torch

# SpeechBrain
from speechbrain.inference.speaker import SpeakerRecognition

from config import MANIFEST_PATH, SPEECH_EMB_DIR, SPEECH_MODEL


def extract_speech_embedding(audio_path, model, data_root):
    """
    提取单个音频的 speaker embedding

    Args:
        audio_path: 音频相对路径
        model: SpeechBrain model
        data_root: 数据根目录

    Returns:
        embedding: numpy array (192,) for ECAPA-TDNN
    """
    full_path = os.path.join(data_root, audio_path)

    if not os.path.exists(full_path):
        print(f"  Warning: Audio not found: {full_path}")
        return None

    try:
        # SpeechBrain 会自动处理音频加载
        signal = model.load_audio(full_path)
        embedding = model.encode_batch(signal)
        return embedding.squeeze().cpu().numpy()
    except Exception as e:
        print(f"  Error processing {full_path}: {e}")
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default='pretrained_models/speechbrain_spkrec-ecapa-voxceleb',
                        help='SpeechBrain model path (local or HuggingFace)')
    parser.add_argument('--data-root', type=str, default='/root/autodl-tmp/vox2_preprocessed_100',
                        help='Data root directory')
    parser.add_argument('--output-dir', type=str, default=SPEECH_EMB_DIR,
                        help='Output directory for embeddings')
    parser.add_argument('--limit', type=int, default=None,
                        help='Limit number of segments (for testing)')
    args = parser.parse_args()

    print("=" * 50)
    print("Extracting Speech Embeddings")
    print("=" * 50)

    # 加载模型
    print(f"\n[1] Loading model: {args.model}")
    if os.path.exists(args.model):
        # 本地模型
        model = SpeakerRecognition.from_hparams(
            source=args.model,
            savedir=args.model
        )
    else:
        # HuggingFace 模型
        model = SpeakerRecognition.from_hparams(
            source=args.model,
            savedir=f"pretrained_models/{args.model.replace('/', '_')}"
        )
    model.eval()

    # 获取 embedding 维度
    print(f"  Model loaded successfully")
    print(f"  Embedding dimension: 192 (ECAPA-TDNN)")

    # 加载 manifest
    print(f"\n[2] Loading manifest...")
    segments = []
    with open(MANIFEST_PATH, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            segments.append({
                'speaker_id': row['speaker_id'],
                'segment_id': row['segment_id'],
                'audio_path': row['audio_path']
            })

    print(f"  Found {len(segments)} segments")

    if args.limit:
        segments = segments[:args.limit]
        print(f"  Limited to {args.limit} segments")

    # 提取 embeddings
    print(f"\n[3] Extracting embeddings...")
    success = 0
    failed = 0

    for seg in tqdm(segments, desc="Processing"):
        speaker_id = seg['speaker_id']
        segment_id = seg['segment_id']
        audio_path = seg['audio_path']

        # 输出路径
        output_dir = os.path.join(args.output_dir, speaker_id)
        output_path = os.path.join(output_dir, f"{segment_id}.npy")

        # 跳过已存在的
        if os.path.exists(output_path):
            success += 1
            continue

        # 提取 embedding
        embedding = extract_speech_embedding(audio_path, model, args.data_root)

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