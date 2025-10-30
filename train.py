#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
読唇術モデル訓練モジュール（簡潔・統一版）
- Pattern B: CNN → LSTM → Temporal Attention 対応モデルを想定
- 途中評価も最終評価も、同一の CTC デコード + UnifiedEvaluationMetrics を使用
"""

import os
import time
import numpy as np

import torch
import torch.nn as nn
import torch.optim as optim
from torch.nn import CTCLoss
from torch.cuda.amp import autocast, GradScaler  # ← torch.amp ではなく torch.cuda.amp を使用
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from matrics_undefined import UnifiedEvaluationMetrics
from utils_pattern_b import ctc_greedy_decode, ids_to_phonemes
try:
    from utils_pattern_b import ctc_beam_search_decode
except Exception:
    ctc_beam_search_decode = None


# --- sample-level PER helper (Levenshtein-based) ---
def _levenshtein_sdi(ref, hyp):
    """
    ref, hyp は音素のリスト（例: ['k','t','n']）
    戻り値: (S, D, I)
    """
    n, m = len(ref), len(hyp)
    dp = [[0]*(m+1) for _ in range(n+1)]
    bt = [[0]*(m+1) for _ in range(n+1)]  # 0:diag, 1:up(del), 2:left(ins)
    for i in range(1, n+1):
        dp[i][0] = i; bt[i][0] = 1
    for j in range(1, m+1):
        dp[0][j] = j; bt[0][j] = 2

    for i in range(1, n+1):
        for j in range(1, m+1):
            cost = 0 if ref[i-1] == hyp[j-1] else 1
            a = dp[i-1][j-1] + cost
            b = dp[i-1][j] + 1
            c = dp[i][j-1] + 1
            if a <= b and a <= c:
                dp[i][j] = a; bt[i][j] = 0
            elif b <= c:
                dp[i][j] = b; bt[i][j] = 1
            else:
                dp[i][j] = c; bt[i][j] = 2

    i, j = n, m
    S = D = I = 0
    while i > 0 or j > 0:
        code = bt[i][j]
        if i > 0 and j > 0 and code == 0:
            if ref[i-1] != hyp[j-1]:
                S += 1
            i -= 1; j -= 1
        elif i > 0 and (j == 0 or code == 1):
            D += 1; i -= 1
        else:
            I += 1; j -= 1
    return S, D, I

def _sequence_per_percent(ref, hyp):
    """PER[%] を返す。ref/hyp は音素列(list[str])"""
    S, D, I = _levenshtein_sdi(ref, hyp)
    N = max(1, len(ref))
    return 100.0 * (S + D + I) / N
# --- end of helper ---


class LipReadingTrainer:
    """読唇術モデル訓練クラス（CTC + 統一評価）"""

    def __init__(self, model, phoneme_encoder, device='cuda', save_dir='checkpoints',
                 early_stopping_metric='val_loss', min_delta=0.0,
                 decode_beam_width: int = 5):   # ← 追加
        ...
        self.decode_beam_width = int(decode_beam_width)

        self.model = model.to(device)
        self.phoneme_encoder = phoneme_encoder
        self.device = device
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)

        # 損失関数（CTC）
        self.criterion = CTCLoss(blank=phoneme_encoder.blank_id, zero_infinity=True)

        # 最適化・スケジューラ・AMP
        self.optimizer = None
        self.scheduler = None
        self.scaler = GradScaler()

        # 統一評価器
        self.evaluator = UnifiedEvaluationMetrics()

        # 訓練履歴
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'ctc_compressed_acc': [],       # = consonant_accuracy(%) を 0-1 に正規化して格納
            'ctc_edit_distance': [],        # = per_edit_distance など
            'ctc_normalized_distance': [],  # = per_per(%) を 0-1 に正規化
            'per_percent': [],              # ← 論文図表用に生の PER[%] も保存
            'lr': [],
            'epoch_time': [],
            'cumulative_time': []
        }

        # 監視設定
        self.min_delta = float(min_delta)
        # 方向: min or max
        self._monitor_mode = 'min' if early_stopping_metric in ('val_loss', 'per_per', 'normalized_distance') else 'max'
        self._best_monitor = float('inf') if self._monitor_mode == 'min' else -float('inf')
        self.best_val_loss = float('inf')  # 保存用（停止判定とは分離）
        self._patience_counter = 0
        self.early_stopping_metric = early_stopping_metric  # 'val_loss' / 'per_per' / 'consonant_accuracy' / 'normalized_distance'
        # 方向は自動推定
        self._monitor_mode = 'min' if early_stopping_metric in ('val_loss', 'per_per', 'normalized_distance') else 'max'
        self._best_monitor = float('inf') if self._monitor_mode == 'min' else -float('inf')

    # ----------------------------
    # セットアップ
    # ----------------------------
    def setup_optimizer(self, optimizer_type='AdamW', lr=1e-4, weight_decay=1e-4):
        """オプティマイザ設定"""
        ot = optimizer_type.lower()
        if ot == 'adam':
            self.optimizer = optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif ot == 'adamw':
            self.optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        elif ot == 'sgd':
            self.optimizer = optim.SGD(self.model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_type}")
        print(f"✓ Optimizer: {optimizer_type} (lr={lr})")

    def setup_scheduler(self, scheduler_type='ReduceLROnPlateau', **kwargs):
        """スケジューラ設定"""
        if scheduler_type == 'ReduceLROnPlateau':
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min',
                factor=kwargs.get('factor', 0.5),
                patience=kwargs.get('patience', 10),
                verbose=True
            )
        elif scheduler_type == 'CosineAnnealingLR':
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=kwargs.get('T_max', 50),
                eta_min=kwargs.get('eta_min', 1e-6)
            )
        elif scheduler_type == 'StepLR':
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer,
                step_size=kwargs.get('step_size', 30),
                gamma=kwargs.get('gamma', 0.1)
            )
        else:
            self.scheduler = None
        print(f"✓ Scheduler: {scheduler_type if scheduler_type else 'None'}")

    # ----------------------------
    # 学習・検証
    # ----------------------------
    def train_epoch(self, train_loader):
        """1エポック学習"""
        self.model.train()
        total_loss, num_batches = 0.0, 0

        for batch in train_loader:
            videos = batch['video'].to(self.device)     # (B,T,1,64,64)
            targets = batch['target'].to(self.device)   # (sum_L,)
            input_lengths = batch['input_length']       # (B,)
            target_lengths = batch['target_length']     # (B,)

            self.optimizer.zero_grad(set_to_none=True)

            # 混合精度
            with autocast():
                outputs = self.model(videos)  # (B,T,C)
                log_probs = torch.nn.functional.log_softmax(outputs, dim=-1).permute(1, 0, 2)  # (T,B,C)
                loss = self.criterion(log_probs, targets, input_lengths, target_lengths)

            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()

            total_loss += float(loss.item())
            num_batches += 1

        return total_loss / max(1, num_batches)

    def validate(self, val_loader):
        """検証（途中評価）— 統一評価器を使用"""
        self.model.eval()
        total_loss = 0.0
        all_predictions, all_targets = [], []

        with torch.no_grad():
            for batch in val_loader:
                x = batch['video'].to(self.device)
                y = batch['target']
                ilen = batch['input_length']
                tlen = batch['target_length']

                out = self.model(x)
                logp = torch.nn.functional.log_softmax(out, dim=-1).permute(1, 0, 2)  # (T,B,C)

                # CTC loss
                loss = self.criterion(logp, y, ilen, tlen)
                total_loss += float(loss.item())

                # ---- decode（ビーム幅で切替 & 安全フォールバック）----
                use_beam = (self.decode_beam_width is not None
                            and self.decode_beam_width >= 2
                            and ctc_beam_search_decode is not None)
                if use_beam:
                    pred_ids = ctc_beam_search_decode(
                        logp, self.phoneme_encoder.blank_id, ilen, beam_width=self.decode_beam_width
                    )
                else:
                    pred_ids = ctc_greedy_decode(logp, self.phoneme_encoder.blank_id, ilen)

                preds = ids_to_phonemes(pred_ids, self.phoneme_encoder)

                # split targets
                off = 0
                for i in range(x.size(0)):
                    tl = int(tlen[i])
                    ids = y[off:off + tl].cpu().tolist()
                    all_targets.append(self.phoneme_encoder.decode_phonemes(ids))
                    off += tl
                all_predictions.extend(preds)

        # PER上位の誤例抽出（そのまま）
        sample_results = []
        for p, t in zip(all_predictions, all_targets):
            per = _sequence_per_percent(t, p)
            if per > 0.0:
                sample_results.append({'per': round(per, 2), 'predicted': p, 'target': t})
        sample_results.sort(key=lambda x: -x['per'])

        metrics = self.evaluator.calculate_all_metrics(all_predictions, all_targets)
        metrics['sample_results'] = sample_results[:10]
        avg_val_loss = total_loss / len(val_loader) if len(val_loader) > 0 else 0.0
        return avg_val_loss, metrics

        
    
    

    # ----------------------------
    # ループ
    # ----------------------------
    def train(self, train_loader, val_loader, epochs=100, early_stopping_patience=20):
        """学習ループ（PERを含む統一メトリクスで進捗管理）"""
        print(f"\n{'=' * 70}\n訓練開始: {epochs}エポック\n{'=' * 70}")

        start_time = time.time()
        patience_counter = 0
        first_epoch = True

        for epoch in range(1, epochs + 1):
            epoch_start = time.time()

            train_loss = self.train_epoch(train_loader)
            val_loss, val_metrics = self.validate(val_loader)

            # スケジューラ更新
            if self.scheduler:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()

            # 履歴
            current_lr = self.optimizer.param_groups[0]['lr']
            epoch_time = time.time() - epoch_start
            cumulative_time = time.time() - start_time

            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)

            # 統一メトリクス → 既存キーへ格納
            consonant_acc = val_metrics.get('consonant_accuracy', 0.0) / 100.0
            self.history['ctc_compressed_acc'].append(consonant_acc)

            edit_dist = val_metrics.get('per_edit_distance', val_metrics.get('edit_distance', 0.0))
            self.history['ctc_edit_distance'].append(edit_dist)

            per_norm = val_metrics.get('per_per', val_metrics.get('per', 0.0)) / 100.0
            self.history['ctc_normalized_distance'].append(per_norm)
            self.history['per_percent'].append(val_metrics.get('per_per', 0.0))

            self.history['lr'].append(current_lr)
            self.history['epoch_time'].append(epoch_time)
            self.history['cumulative_time'].append(cumulative_time)

            # ログ
            print(
                f"Epoch {epoch}/{epochs} | "
                f"Loss: {train_loss:.4f}/{val_loss:.4f} | "
                f"Acc: {val_metrics.get('consonant_accuracy', 0.0):.2f}% | "
                f"PER: {val_metrics.get('per_per', val_metrics.get('per', 0.0)):.2f}% | "
                f"LR: {current_lr:.2e} | "
                f"Time: {epoch_time:.1f}s",
                end=""
            )

            # 詳細（5エポック毎）
            if epoch % 5 == 0 or epoch == 1:
                print("\n  詳細:")
                print(f"    Train Loss: {train_loss:.4f}")
                print(f"    Val   Loss: {val_loss:.4f}")
                print(f"    Consonant Acc: {val_metrics.get('consonant_accuracy', 0.0):.2f}%")
                print(f"    PER: {val_metrics.get('per_per', val_metrics.get('per', 0.0)):.2f}%")
                print(f"    Edit Distance: {edit_dist:.2f}")
                if first_epoch:
                    print(f"    [DEBUG] metrics keys: {list(val_metrics.keys())}")
                    first_epoch = False
            else:
                print()  # 改行

            # ===== EarlyStopping: メトリクス選択 =====
            if self.early_stopping_metric == 'val_loss':
                monitor = val_loss
            elif self.early_stopping_metric == 'per_per':
                monitor = val_metrics.get('per_per', 1e9)  # 低いほど良い
            elif self.early_stopping_metric == 'consonant_accuracy':
                monitor = val_metrics.get('consonant_accuracy', 0.0)  # 高いほど良い
            else:  # 'normalized_distance' 等
                monitor = self.history['ctc_normalized_distance'][-1]

            is_better = (monitor < self._best_monitor) if self._monitor_mode == 'min' else (monitor > self._best_monitor)
            # 既存の val_loss も併存して保持（後方互換）
            # ====== モニター値の決定（早期終了はこれだけを見る） ======
            if self.early_stopping_metric == 'val_loss':
                monitor = val_loss
            elif self.early_stopping_metric == 'per_per':
                monitor = val_metrics.get('per_per', float('inf'))  # 低い方が良い
            elif self.early_stopping_metric == 'consonant_accuracy':
                monitor = val_metrics.get('consonant_accuracy', float('-inf'))  # 高い方が良い
            else:  # 'normalized_distance' など
                monitor = self.history['ctc_normalized_distance'][-1]

            # 改善判定（min_delta考慮）
            if self._monitor_mode == 'min':
                improved = (monitor < (self._best_monitor - self.min_delta))
            else:
                improved = (monitor > (self._best_monitor + self.min_delta))

            if improved:
                self._best_monitor = monitor
                self._patience_counter = 0
                # 監視対象ベストのチェックポイント名はわかりやすく
                self.save_checkpoint(epoch, is_best=False)
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'monitor': self.early_stopping_metric,
                    'best_monitor_value': self._best_monitor,
                    'history': self.history,
                    'phoneme_encoder': self.phoneme_encoder,
                }, os.path.join(self.save_dir, f'best_{self.early_stopping_metric}.pth'))
                print(f"  ← ✓ Best {self.early_stopping_metric} updated: {self._best_monitor:.4f}")
            else:
                self._patience_counter += 1

            # 参考として val_loss ベストも別枠で保存（patienceはリセットしない）
            if val_loss < self.best_val_loss - 0.0:
                self.best_val_loss = val_loss
                torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': self.optimizer.state_dict(),
                    'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
                    'best_val_loss': self.best_val_loss,
                    'history': self.history,
                    'phoneme_encoder': self.phoneme_encoder,
                }, os.path.join(self.save_dir, 'best_val_loss.pth'))
                print("  ← ✓ Best val_loss updated")

            # 定期保存（任意）

            # 定期保存
            if epoch % 10 == 0:
                self.save_checkpoint(epoch, is_best=False)

            # 早期終了
            if self._patience_counter >= early_stopping_patience:
                print(f"\nEarly stopping at epoch {epoch} "
                                            f"(no improvement in {self.early_stopping_metric} for {early_stopping_patience} epochs)")
                break

        total_time = time.time() - start_time
        print(f"\n{'=' * 70}\n訓練完了\n  総時間: {total_time/3600:.2f}時間\n  最良Val Loss: {self.best_val_loss:.4f}\n{'=' * 70}")
        return self.history

    # ----------------------------
    # 保存・復帰・可視化
    # ----------------------------
    def save_checkpoint(self, epoch, is_best=False):
        """チェックポイント保存"""
        ckpt = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'best_val_loss': self.best_val_loss,
            'history': self.history,
            'phoneme_encoder': self.phoneme_encoder,
        }
        fname = 'best_model.pth' if is_best else f'checkpoint_epoch_{epoch}.pth'
        torch.save(ckpt, os.path.join(self.save_dir, fname))

    def load_checkpoint(self, checkpoint_path):
        """チェックポイント読み込み"""
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(ckpt['model_state_dict'])
        self.optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        if self.scheduler and ckpt.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(ckpt['scheduler_state_dict'])
        self.best_val_loss = ckpt.get('best_val_loss', float('inf'))
        self.history = ckpt.get('history', self.history)
        print(f"✓ Checkpoint loaded: Epoch {ckpt.get('epoch', '?')}")
        return ckpt.get('epoch', 0)

    def plot_history(self, save_path=None):
        """訓練履歴のプロット（mainで画像保存に使用）"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        epochs = range(1, len(self.history['train_loss']) + 1)

        # Loss
        axes[0, 0].plot(epochs, self.history['train_loss'], label='Train', linewidth=2)
        axes[0, 0].plot(epochs, self.history['val_loss'], label='Validation', linewidth=2)
        axes[0, 0].set_title('Loss Curve', fontweight='bold')
        axes[0, 0].set_xlabel('Epoch'); axes[0, 0].set_ylabel('Loss'); axes[0, 0].legend(); axes[0, 0].grid(True, alpha=0.3)

        # Accuracy (consonant_accuracy を 0-1 で)
        axes[0, 1].plot(epochs, self.history['ctc_compressed_acc'], linewidth=2)
        axes[0, 1].set_title('Consonant Accuracy'); axes[0, 1].set_xlabel('Epoch'); axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].set_ylim([0, 1]); axes[0, 1].grid(True, alpha=0.3)

        # Edit Distance
        axes[0, 2].plot(epochs, self.history['ctc_edit_distance'], linewidth=2)
        axes[0, 2].set_title('Edit Distance'); axes[0, 2].set_xlabel('Epoch'); axes[0, 2].set_ylabel('Distance'); axes[0, 2].grid(True, alpha=0.3)

        # Normalized PER
        axes[1, 0].plot(epochs, self.history['ctc_normalized_distance'], linewidth=2)
        axes[1, 0].set_title('PER (Normalized)'); axes[1, 0].set_xlabel('Epoch'); axes[1, 0].set_ylabel('PER')
        axes[1, 0].set_ylim([0, 1]); axes[1, 0].grid(True, alpha=0.3)

        # PER [%] 追加（論文図表向け）
        axes[1, 1].plot(epochs, self.history['per_percent'], linewidth=2)
        axes[1, 1].set_title('PER [%]'); axes[1, 1].set_xlabel('Epoch'); axes[1, 1].set_ylabel('PER [%]')
        axes[1, 1].grid(True, alpha=0.3)

        # Learning Rate（右下に移動）
        axes[1, 2].plot(epochs, self.history['lr'], linewidth=2)
        axes[1, 2].set_title('Learning Rate'); axes[1, 2].set_xlabel('Epoch'); axes[1, 2].set_ylabel('LR')
        axes[1, 2].set_yscale('log'); axes[1, 2].grid(True, alpha=0.3)

        # Epoch Time（左下に移動）
        axes[0, 2].plot(epochs, self.history['epoch_time'], linewidth=2)
        avg_t = np.mean(self.history['epoch_time']) if self.history['epoch_time'] else 0.0
        axes[0, 2].axhline(y=avg_t, color='red', linestyle='--', label=f'Avg: {avg_t:.1f}s')
        axes[0, 2].set_title('Time per Epoch'); axes[0, 2].set_xlabel('Epoch'); axes[0, 2].set_ylabel('Time (s)')
        axes[0, 2].legend(); axes[0, 2].grid(True, alpha=0.3)

        plt.suptitle('Training Progress', fontsize=16, fontweight='bold')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=200, bbox_inches='tight')
            print(f"✓ Training history saved: {save_path}")
        plt.close()


# ----------------------------
# 最終評価（validate と同じ“正”を使う）
# ----------------------------
def evaluate_model(model, data_loader, phoneme_encoder, device,
                   show_samples=False, num_samples=5, beam_width=5):
    """最終評価。途中評価と同一経路（CTCデコード＋統一メトリクス）"""
    model.eval()
    evaluator = UnifiedEvaluationMetrics()

    all_predictions, all_targets = [], []
    with torch.no_grad():
        for batch in data_loader:
            x = batch['video'].to(device)
            y = batch['target']
            ilen = batch['input_length']
            tlen = batch['target_length']

            out = model(x)
            logp = torch.nn.functional.log_softmax(out, dim=-1).permute(1, 0, 2)  # (T,B,C)

            # ---- decode (beam_widthで切替) ----
            if beam_width and (beam_width >= 2) and (ctc_beam_search_decode is not None):
                pred_ids = ctc_beam_search_decode(
                    logp, phoneme_encoder.blank_id, ilen, beam_width=beam_width
                )
            else:
                pred_ids = ctc_greedy_decode(logp, phoneme_encoder.blank_id, ilen)

            preds = ids_to_phonemes(pred_ids, phoneme_encoder)

            # targets
            off = 0
            for i in range(x.size(0)):
                tl = int(tlen[i])
                ids = y[off:off + tl].cpu().tolist()
                all_targets.append(phoneme_encoder.decode_phonemes(ids))
                off += tl
            all_predictions.extend(preds)

    # PER上位の誤例抽出
    sample_results = []
    for p, t in zip(all_predictions, all_targets):
        per = _sequence_per_percent(t, p)
        if per > 0.0:
            sample_results.append({'per': round(per, 2), 'predicted': p, 'target': t})
    sample_results.sort(key=lambda x: -x['per'])

    metrics = evaluator.calculate_all_metrics(all_predictions, all_targets)
    if show_samples:
        print("\n[Top 10 Incorrect Samples by PER]")
        for i, s in enumerate(sample_results[:10], 1):
            print(f"{i:2d}) PER={s['per']:>6.2f}% | pred: {' '.join(s['predicted'][:20])} || "
                  f"tgt: {' '.join(s['target'][:20])}")

    return {
        'ctc_compressed_acc': metrics.get('exact_match_consonant_exact_match_rate', 0.0),
        'edit_distance': metrics.get('per_total_errors', 0.0),
        'normalized_distance': (metrics.get('per_per', 0.0) / 100.0) if metrics.get('per_per') is not None else 0.0,
        'avg_per': metrics.get('per_per', 0.0),
        'raw': {
            **metrics,
            'predictions': all_predictions,
            'targets': all_targets,
            'sample_results': sample_results[:10],
        },
    }



if __name__ == "__main__":
    print("train.py (統一・簡潔版) loaded")
