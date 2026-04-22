#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
构建 verification pairs

输出:
- pairs_train.csv
- pairs_val.csv
- pairs_test.csv

格式:
enrollment_speaker,enrollment_segment,verification_speaker,verification_segment,label
id00012,00001_00,id00012,00002_00,1
id00012,00001_00,id00015,00001_00,0
"""

import os
import csv
import random
import argparse
from collections import defaultdict
from config import (
    MANIFEST_PATH, PAIRS_DIR,
    POS_PAIRS_PER_SPEAKER, NEG_RATIO
)


def load_manifest(manifest_path):
    """
    加载 manifest，按 speaker 组织数据

    Returns:
        speaker_to_segments: {speaker_id: [(segment_id, face_path, lip_path, audio_path), ...]}
    """
    speaker_to_segments = defaultdict(list)

    with open(manifest_path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            speaker_id = row['speaker_id']
            segment_id = row['segment_id']
            face_path = row['face_path']
            lip_path = row['lip_path']
            audio_path = row['audio_path']

            speaker_to_segments[speaker_id].append({
                'segment_id': segment_id,
                'face_path': face_path,
                'lip_path': lip_path,
                'audio_path': audio_path
            })

    return speaker_to_segments


def split_speakers(speaker_to_segments, train_ratio=0.70, val_ratio=0.10):
    """
    划分 speakers 到 train/val/test

    默认划分: 70 train, 10 val, 20 test (对于100 speakers)

    Returns:
        train_speakers, val_speakers, test_speakers
    """
    all_speakers = sorted(speaker_to_segments.keys())
    random.seed(42)
    random.shuffle(all_speakers)

    n = len(all_speakers)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)

    train_speakers = all_speakers[:n_train]
    val_speakers = all_speakers[n_train:n_train + n_val]
    test_speakers = all_speakers[n_train + n_val:]

    return train_speakers, val_speakers, test_speakers


def build_pairs_for_split(speaker_to_segments, speakers, pos_pairs_per_speaker=50, neg_ratio=1):
    """
    为单个 split 构建 pairs

    Args:
        speaker_to_segments: speaker -> segments 映射
        speakers: 该 split 的 speaker 列表
        pos_pairs_per_speaker: 每个 speaker 生成多少正样本对
        neg_ratio: 负样本/正样本 比例

    Returns:
        pairs: [(enrollment_speaker, enrollment_segment, verification_speaker, verification_segment, label), ...]
    """
    pairs = []
    speakers = list(speakers)

    # 过滤只有该 split 的 speakers
    split_segments = {s: speaker_to_segments[s] for s in speakers if s in speaker_to_segments}

    # ========== 正样本对 ==========
    for speaker in speakers:
        if speaker not in split_segments:
            continue

        segments = split_segments[speaker]
        if len(segments) < 2:
            continue

        # 生成正样本对
        n_pairs = min(pos_pairs_per_speaker, len(segments) * (len(segments) - 1) // 2)

        count = 0
        attempts = 0
        max_attempts = n_pairs * 10

        while count < n_pairs and attempts < max_attempts:
            seg1, seg2 = random.sample(segments, 2)
            pairs.append({
                'enrollment_speaker': speaker,
                'enrollment_segment': seg1['segment_id'],
                'verification_speaker': speaker,
                'verification_segment': seg2['segment_id'],
                'label': 1,
                'enrollment_face': seg1['face_path'],
                'enrollment_audio': seg1['audio_path'],
                'verification_face': seg2['face_path'],
                'verification_audio': seg2['audio_path']
            })
            count += 1
            attempts += 1

    n_pos = len(pairs)
    n_neg = int(n_pos * neg_ratio)

    # ========== 负样本对 ==========
    neg_count = 0
    attempts = 0
    max_attempts = n_neg * 10

    while neg_count < n_neg and attempts < max_attempts:
        spk1, spk2 = random.sample(speakers, 2)

        if spk1 not in split_segments or spk2 not in split_segments:
            attempts += 1
            continue

        seg1 = random.choice(split_segments[spk1])
        seg2 = random.choice(split_segments[spk2])

        pairs.append({
            'enrollment_speaker': spk1,
            'enrollment_segment': seg1['segment_id'],
            'verification_speaker': spk2,
            'verification_segment': seg2['segment_id'],
            'label': 0,
            'enrollment_face': seg1['face_path'],
            'enrollment_audio': seg1['audio_path'],
            'verification_face': seg2['face_path'],
            'verification_audio': seg2['audio_path']
        })
        neg_count += 1
        attempts += 1

    print(f"  Generated {n_pos} positive pairs, {neg_count} negative pairs")

    return pairs


def save_pairs(pairs, output_path):
    """保存 pairs 到 CSV"""
    if not pairs:
        print(f"  No pairs to save for {output_path}")
        return

    fieldnames = [
        'enrollment_speaker', 'enrollment_segment',
        'verification_speaker', 'verification_segment',
        'label', 'enrollment_face', 'enrollment_audio',
        'verification_face', 'verification_audio'
    ]

    with open(output_path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(pairs)

    print(f"  Saved {len(pairs)} pairs to {output_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pos-pairs', type=int, default=10,
                        help='Positive pairs per speaker (default: 10 for balanced dataset)')
    parser.add_argument('--neg-ratio', type=int, default=1,
                        help='Negative/Positive ratio')
    args = parser.parse_args()

    print("=" * 50)
    print("Building Verification Pairs")
    print("=" * 50)

    # 加载数据
    print("\n[1] Loading manifest...")
    speaker_to_segments = load_manifest(MANIFEST_PATH)
    print(f"  Found {len(speaker_to_segments)} speakers")
    for spk in list(speaker_to_segments.keys())[:3]:
        print(f"    {spk}: {len(speaker_to_segments[spk])} segments")

    # 划分 speakers
    print("\n[2] Splitting speakers...")
    train_speakers, val_speakers, test_speakers = split_speakers(speaker_to_segments)
    print(f"  Train: {len(train_speakers)} speakers")
    print(f"  Val:   {len(val_speakers)} speakers")
    print(f"  Test:  {len(test_speakers)} speakers")

    # 保存 speaker 划分
    speaker_split_path = os.path.join(PAIRS_DIR, 'speaker_split.txt')
    with open(speaker_split_path, 'w') as f:
        f.write(f"# Train speakers ({len(train_speakers)})\n")
        for s in train_speakers:
            f.write(f"train,{s}\n")
        f.write(f"\n# Val speakers ({len(val_speakers)})\n")
        for s in val_speakers:
            f.write(f"val,{s}\n")
        f.write(f"\n# Test speakers ({len(test_speakers)})\n")
        for s in test_speakers:
            f.write(f"test,{s}\n")
    print(f"  Saved speaker split to {speaker_split_path}")

    # 构建 pairs
    print("\n[3] Building pairs...")

    print("\n  Train set:")
    train_pairs = build_pairs_for_split(
        speaker_to_segments, train_speakers,
        pos_pairs_per_speaker=args.pos_pairs,
        neg_ratio=args.neg_ratio
    )

    print("\n  Val set:")
    val_pairs = build_pairs_for_split(
        speaker_to_segments, val_speakers,
        pos_pairs_per_speaker=args.pos_pairs,
        neg_ratio=args.neg_ratio
    )

    print("\n  Test set:")
    test_pairs = build_pairs_for_split(
        speaker_to_segments, test_speakers,
        pos_pairs_per_speaker=args.pos_pairs,
        neg_ratio=args.neg_ratio
    )

    # 保存
    print("\n[4] Saving pairs...")
    save_pairs(train_pairs, os.path.join(PAIRS_DIR, 'pairs_train.csv'))
    save_pairs(val_pairs, os.path.join(PAIRS_DIR, 'pairs_val.csv'))
    save_pairs(test_pairs, os.path.join(PAIRS_DIR, 'pairs_test.csv'))

    print("\n" + "=" * 50)
    print("Done!")
    print("=" * 50)


if __name__ == '__main__':
    main()