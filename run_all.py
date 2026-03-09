#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
一键运行整个 verification pipeline

Step 1: 构建 pairs
Step 2: 提取 speech embeddings
Step 3: 提取 face embeddings
Step 4: 评估 (speech-only, face-only, fusion)
"""

import os
import subprocess
import sys


def run_command(cmd, description):
    """运行命令并打印结果"""
    print("\n" + "=" * 60)
    print(f"[RUNNING] {description}")
    print("=" * 60)
    print(f"Command: {cmd}")
    print()

    result = subprocess.run(cmd, shell=True)

    if result.returncode != 0:
        print(f"\n[ERROR] {description} failed!")
        return False

    print(f"\n[DONE] {description}")
    return True


def main():
    print("=" * 60)
    print("MULTIMODAL VIDEO VERIFICATION PIPELINE")
    print("=" * 60)

    steps = [
        # Step 1: 构建 pairs
        ("python3 build_pairs.py --pos-pairs 50 --neg-ratio 1",
         "Step 1: Building verification pairs"),

        # Step 2: 提取 speech embeddings
        ("python3 extract_speech_embeddings.py",
         "Step 2: Extracting speech embeddings"),

        # Step 3: 提取 face embeddings
        ("python3 extract_face_embeddings.py",
         "Step 3: Extracting face embeddings"),

        # Step 4: 评估 val set (调参)
        ("python3 evaluate_verification.py --split val",
         "Step 4a: Evaluating on validation set"),

        # Step 5: 评估 test set (最终结果)
        ("python3 evaluate_verification.py --split test",
         "Step 4b: Evaluating on test set"),
    ]

    for cmd, desc in steps:
        success = run_command(cmd, desc)
        if not success:
            print(f"\n[ABORT] Pipeline stopped at: {desc}")
            return

    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE!")
    print("=" * 60)
    print("\nResults saved in: /root/autodl-tmp/verification/results/")
    print("\nNext steps:")
    print("  1. Check results_val.txt to find best α")
    print("  2. Check results_test.txt for final evaluation")
    print("  3. Review ROC curves and score distributions")


if __name__ == '__main__':
    main()