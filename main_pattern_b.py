#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
読唇術プロジェクト メインスクリプト (Pattern B対応・評価指標統一版)
- Pattern B: CNN → LSTM → Temporal Attention
- Sigmoid/Softmax簡単切り替え
"""

import os
import sys
import argparse
import torch
from pathlib import Path
import numpy as np

# モジュールインポート
print("モジュール読み込み中...")
from phoneme_analysis_unified import analyze_phonemes_unified
from matrics_undefined import UnifiedEvaluationMetrics
from dataset import create_dataloaders
from train import LipReadingTrainer, evaluate_model
from utils_pattern_b import (
    Config, set_seed, setup_logging, check_data_paths,
    check_gpu_availability, create_directories, save_results,
    print_model_info, MetricsCalculator
)


# =========================================================
# 引数と設定処理
# =========================================================
def parse_arguments():
    """コマンドライン引数パース"""
    parser = argparse.ArgumentParser(description='読唇術モデル訓練・評価 (Pattern B)')

    parser.add_argument('--mode', type=str, choices=['train', 'eval', 'test'],
                        default='train', help='実行モード')
    parser.add_argument('--config', type=str, default='config.yaml',
                        help='設定ファイルパス')

    parser.add_argument('--train_csv', type=str, help='訓練用CSVパス')
    parser.add_argument('--valid_csv', type=str, help='検証用CSVパス')
    parser.add_argument('--test_csv', type=str, help='テスト用CSVパス')
    parser.add_argument('--checkpoint', type=str, help='チェックポイントパス')

    # Attention設定
    parser.add_argument('--attention-type', type=str, choices=['sigmoid', 'softmax'],
                        help='Attention type: sigmoid (推奨) or softmax')
    parser.add_argument('--temperature', type=float, help='Attention temperature (0.1-1.0)')

    # 訓練パラメータ
    parser.add_argument('--epochs', type=int, help='エポック数')
    parser.add_argument('--batch_size', type=int, help='バッチサイズ')
    parser.add_argument('--lr', type=float, help='学習率')

    # その他
    parser.add_argument('--device', type=str, choices=['cpu', 'cuda', 'auto'],
                        default='auto', help='使用デバイス')
    parser.add_argument('--seed', type=int, default=42, help='乱数シード')
    parser.add_argument('--debug', action='store_true', help='デバッグモード')
    return parser.parse_args()


def setup_config(args):
    """設定セットアップ"""
    config = Config(args.config if os.path.exists(args.config) else None)

    # 引数上書き
    if args.train_csv: config['data']['train_csv'] = args.train_csv
    if args.valid_csv: config['data']['valid_csv'] = args.valid_csv
    if args.test_csv: config['data']['test_csv'] = args.test_csv
    if args.epochs: config['training']['epochs'] = args.epochs
    if args.batch_size: config['data']['batch_size'] = args.batch_size
    if args.lr: config['training']['lr'] = args.lr

    if args.attention_type: config['model']['attention_type'] = args.attention_type
    if args.temperature: config['model']['temperature'] = args.temperature

    if args.device == 'auto':
        config['device'] = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        config['device'] = args.device

    config['debug'] = args.debug
    return config


# =========================================================
# モデル生成
# =========================================================
def create_model_from_config(config):
    """ConfigからPattern Bモデルを作成"""
    from model_pattern_b import create_improved_pattern_a_model
    model = create_improved_pattern_a_model(
        num_classes=config['model']['num_classes'],
        dropout_rate=config['model']['dropout_rate'],
        attention_type=config['model']['attention_type'],
        temperature=config['model']['temperature'],
        dual_attention=config['model'].get('dual_attention', False)
    )
    return model


# =========================================================
# 学習メイン
# =========================================================
def train_model(config, args):
    """モデル訓練"""
    config.print_attention_config()

    print("\nデータローダー作成中...")
    train_loader, valid_loader, phoneme_encoder = create_dataloaders(
    train_csv_path=config['data']['train_csv'],
    valid_csv_path=config['data']['valid_csv'],
    batch_size=config['data']['batch_size'],
    num_workers=config['data']['num_workers'],
    augmentation_config=None,
    max_length=config['data'].get('max_length', 40),
)


    print("\nPattern B モデル作成中...")
    model = create_model_from_config(config)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n✓ モデルパラメータ数: {total_params:,}")
    input_shape = (
        config['data']['batch_size'],
        config['data']['max_length'],
        config['model']['input_channels'],
        config['data']['input_size'],
        config['data']['input_size']
    )
    print_model_info(model, input_shape)

    trainer = LipReadingTrainer(
        model=model,
        phoneme_encoder=phoneme_encoder,
        device=config['device'],
        save_dir=config['save']['checkpoint_dir'],
        early_stopping_metric=config['training'].get('early_stopping_metric', 'val_loss')
    )
    trainer.setup_optimizer(
        optimizer_type=config['training']['optimizer'],
        lr=config['training']['lr'],
        weight_decay=config['training']['weight_decay']
    )
    scheduler_params = config['training'].get('scheduler_params', {})
    trainer.setup_scheduler(
        scheduler_type=config['training']['scheduler'],
        **scheduler_params
    )

    # チェックポイント読み込み
    start_epoch = 0
    if args.checkpoint and os.path.exists(args.checkpoint):
        print(f"\nチェックポイント読み込み: {args.checkpoint}")
        start_epoch = trainer.load_checkpoint(args.checkpoint)

    # 学習ループ
    print("\n" + "=" * 70)
    print("訓練開始")
    print("=" * 70)
    history = trainer.train(
        train_loader=train_loader,
        val_loader=valid_loader,
        epochs=config['training']['epochs'],
        early_stopping_patience=config['training'].get('early_stopping_patience', 200)
    )

    # ===============================================
    # ✅ 統一された最終評価（途中評価と同じEvaluatorを使用）
    # ===============================================
    print("\n" + "=" * 70)
    print("最終評価指標計算中（validateと同一ロジック）...")
    print("=" * 70)
    final = evaluate_model(model, valid_loader, phoneme_encoder, config['device'])
    mm = final['raw']

    print("\n" + "=" * 70)
    print(" 最終評価サマリー")
    print("=" * 70)
    print(f"PER (音素誤り率):     {mm['per_per']:.2f}%")
    print(f"子音完全一致率:       {mm['exact_match_consonant_exact_match_rate']:.2f}%")
    print(f"最初/最後の子音正解率: {mm['position_first_accuracy']:.2f}% / {mm['position_last_accuracy']:.2f}%")

    import json
    metrics_path = os.path.join(config['save']['result_dir'], 'final_metrics.json')
    os.makedirs(config['save']['result_dir'], exist_ok=True)
    with open(metrics_path, 'w', encoding='utf-8') as f:
        json.dump(mm, f, indent=2, ensure_ascii=False)
    print(f"\n✓ 評価指標を保存: {metrics_path}")

    # ===============================================
    # Attention可視化 + 音素分析（既存のまま）
    # ===============================================
    try:
        print("\n" + "=" * 70)
        print("Attention可視化 + サンプル評価")
        print("=" * 70)
        from attention_visualizer import visualize_attention_with_samples
        attention_result = visualize_attention_with_samples(
            model=model,
            data_loader=valid_loader,
            phoneme_encoder=phoneme_encoder,
            device=config['device'],
            num_samples=5,
            save_dir=os.path.join(config['save']['result_dir'], 'attention_visualization')
        )
        print(f"\n✓ Attention可視化完了")
        print(f"  - 可視化画像: {len(attention_result['correct_samples']) + len(attention_result['incorrect_samples'])}枚")
        print(f"  - 正解率: {attention_result['accuracy']*100:.1f}%")
    except Exception as e:
        print(f"⚠ Attention可視化エラー: {e}")
        import traceback; traceback.print_exc()

    print("\n音素別詳細分析を実行中...")
    analysis_dir = os.path.join(config['save']['result_dir'], 'phoneme_analysis')
    os.makedirs(analysis_dir, exist_ok=True)
    analyze_phonemes_unified(
        predictions=final['raw'].get('predictions', []),
        targets=final['raw'].get('targets', []),
        save_dir=analysis_dir,
        apply_collapse=True
    )

    print("\n" + "=" * 70)
    print("✓ すべての処理が完了しました")
    print("=" * 70)


# =========================================================
# 評価モード
# =========================================================
def evaluate_model_mode(config, args):
    """評価モード"""
    print("\n" + "=" * 70)
    print("評価モード")
    print("=" * 70)

    print("\nテストデータローダー作成中...")
    _, test_loader, phoneme_encoder = create_dataloaders(
    train_csv_path=config['data'].get('train_csv'),  # エンコーダー用
    valid_csv_path=config['data']['test_csv'],
    batch_size=config['data']['batch_size'],
    num_workers=config['data']['num_workers'],
    augmentation_config=None,
    max_length=config['data'].get('max_length', 40),
)


    print("\nモデル作成中...")
    model = create_model_from_config(config)

    if not args.checkpoint:
        raise ValueError("評価モードではチェックポイント(--checkpoint)が必須です")
    if not os.path.exists(args.checkpoint):
        raise FileNotFoundError(f"チェックポイントが見つかりません: {args.checkpoint}")

    print(f"\nチェックポイント読み込み: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=config['device'])
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(config['device'])

    print("\n最終評価を実行中...")
    final = evaluate_model(model, test_loader, phoneme_encoder, config['device'])
    mm = final['raw']

    print("\n" + "=" * 70)
    print("テストセット評価結果")
    print("=" * 70)
    print(f"PER (音素誤り率):     {mm['per_per']:.2f}%")
    print(f"子音完全一致率:       {mm['exact_match_consonant_exact_match_rate']:.2f}%")

    analysis_dir = os.path.join(config['save']['result_dir'], 'phoneme_analysis')
    os.makedirs(analysis_dir, exist_ok=True)

    analysis = analyze_phonemes_unified(
        predictions=final['raw']['predictions'],
        targets=final['raw']['targets'],
        labels=getattr(phoneme_encoder, 'consonants', None),  # 子音セットを固定順で
        save_dir=analysis_dir,
        top_k=5,
        plot_confusion=True,
    )

    print("\n--- 音素別分析 ---")
    print(f"Overall Acc: {analysis['overall_accuracy']*100:.2f}%")
    print(f"Macro   Acc: {analysis['macro_accuracy']*100:.2f}%")
    
    print("\n✓ 評価完了")
    return mm


# =========================================================
# エントリポイント
# =========================================================
def main():
    args = parse_arguments()
    config = setup_config(args)
    set_seed(config['seed'])
    check_gpu_availability()
    create_directories(config)

    if not check_data_paths(config):
        print("エラー: データファイルが見つかりません")
        return

    if args.mode == 'train':
        train_model(config, args)
    elif args.mode in ['eval', 'test']:
        evaluate_model_mode(config, args)
    else:
        raise ValueError(f"未知のモード: {args.mode}")

    print("\n処理完了")


if __name__ == "__main__":
    main()
