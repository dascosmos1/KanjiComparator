"""
Train the Siamese comparator.

  python scripts/train.py --dataset cache                                   # every cache found (etl/, synth/)
  python scripts/train.py --dataset cache --data-dir data/processed/synth   # only the synthetic cache
  python scripts/train.py --dataset legacy     # reference images + data/raw/handwriting/meta.csv

`--dataset etl` is an alias of `--dataset cache`.

The best epoch (by validation AUC) is saved together with its calibrated
threshold, so evaluate.py picks the right preprocessing and threshold.
"""
import argparse
import json
import os

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from kanji_comparator.config import *
from kanji_comparator.models.siamese_cnn import KanjiSiameseNetwork, ContrastiveLoss
from kanji_comparator.checkpoint import load_checkpoint, save_checkpoint
from kanji_comparator.metrics import format_summary, run_inference, summarize, threshold_at_fpr, youden_threshold
from kanji_comparator.visualize import (
    plot_loss_curves,
    plot_distance_distributions,
    plot_roc_curve,
    plot_confusion_matrix,
    plot_accuracy_curve,
)

THRESHOLD = 1.0  # fixed distance used only for the per-epoch accuracy curve

train_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    # fill=255: images are black-on-white, so pad with white (the default 0 adds black borders).
    transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.85, 1.15), shear=8, fill=255),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

val_transform = transforms.Compose([
    transforms.Resize(IMG_SIZE),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def build_datasets(args):
    """Return (train_ds, val_ds, preprocess_mode)."""
    if args.dataset == 'legacy':
        from kanji_comparator.data.legacy_dataset import KanjiPairsDataset
        full_dataset = KanjiPairsDataset(DATA_PATH, transform=train_transform)
        val_dataset_full = KanjiPairsDataset(DATA_PATH, transform=val_transform)
        train_size = int(0.7 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        generator = torch.Generator().manual_seed(SPLIT_SEED)
        train_dataset, _ = random_split(full_dataset, [train_size, val_size], generator=generator)
        generator = torch.Generator().manual_seed(SPLIT_SEED)
        _, val_dataset = random_split(val_dataset_full, [train_size, val_size], generator=generator)
        return train_dataset, val_dataset, 'legacy'

    from kanji_comparator.data.etl_dataset import ETLPairsDataset
    print(f"caches: {', '.join(args.data_dir)}")
    train_dataset = ETLPairsDataset('train', train_transform, data_dirs=args.data_dir,
                                    hard_negative_ratio=args.hard_negative_ratio, chars_file=args.chars_file)
    val_dataset = ETLPairsDataset('val', val_transform, data_dirs=args.data_dir, max_samples=VAL_MAX_SAMPLES,
                                  chars_file=args.chars_file)
    return train_dataset, val_dataset, 'normalize'


def default_data_dirs():
    return [d for d in (ETL_DIR, SYNTH_DIR) if os.path.exists(os.path.join(d, 'meta.csv'))]


def make_loader(ds, shuffle, workers):
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=workers,
                      persistent_workers=workers > 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['legacy', 'cache', 'etl'], default='legacy')
    p.add_argument('--data-dir', nargs='+', default=None,
                   help='Cache folder(s) for --dataset cache (default: every existing one of etl/, synth/)')
    p.add_argument('--epochs', type=int, default=EPOCHS)
    p.add_argument('--lr', type=float, default=LR)
    p.add_argument('--chars-file', default=CHARS_FILE,
                   help='Only these characters (UTF-8 text file); always restricted to kanji + kana')
    p.add_argument('--hard-negative-ratio', type=float, default=HARD_NEGATIVE_RATIO)
    p.add_argument('--init', default=None, help='Start from these weights (fine-tuning / pretraining)')
    p.add_argument('--out', default=None, help=f'Checkpoint path (default {LEGACY_MODEL_PATH} / {CACHE_MODEL_PATH})')
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--max-fpr-hard', type=float, default=0.05,
                   help='Also report the threshold that keeps hard-negative FPR below this')
    args = p.parse_args()
    if args.dataset == 'etl':
        args.dataset = 'cache'
    if args.dataset == 'cache':
        args.data_dir = args.data_dir or default_data_dirs()
        if not args.data_dir:
            raise SystemExit('No cache found: run prepare_etl.py or generate_synthetic.py first')
    out_path = args.out or (LEGACY_MODEL_PATH if args.dataset == 'legacy' else CACHE_MODEL_PATH)

    print("load dataset")
    train_dataset, val_dataset, preprocess = build_datasets(args)
    val_kinds = getattr(val_dataset, 'pair_kinds', None)
    train_loader = make_loader(train_dataset, True, args.workers)
    val_loader = make_loader(val_dataset, False, args.workers)

    print("create model")
    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"Using device: {device}")

    model = KanjiSiameseNetwork(IMG_SIZE[0]).to(device)
    if args.init:
        state, init_meta = load_checkpoint(args.init, device)
        init_size = init_meta.get('img_size', [64, 64])[0]
        if init_size != IMG_SIZE[0]:
            raise SystemExit(f'--init {args.init} was trained at {init_size}px but IMG_SIZE is {IMG_SIZE[0]}px')
        model.load_state_dict(state)
        print(f"Initialised from {args.init}")
    criterion = ContrastiveLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

    train_losses, val_losses, val_accuracies = [], [], []
    best = {'auc': -1.0}
    best_state = None

    print("train")
    for epoch in range(args.epochs):
        # --- Training ---
        model.train()
        total_loss = 0.0
        for img1, img2, label in train_loader:
            img1, img2, label = img1.to(device), img2.to(device), label.to(device)
            optimizer.zero_grad()
            out1, out2 = model(img1, img2)
            loss = criterion(out1, out2, label)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_train_loss = total_loss / len(train_loader)
        train_losses.append(avg_train_loss)

        # --- Validation ---
        dists, labels, avg_val_loss = run_inference(model, val_loader, device, criterion)
        val_losses.append(avg_val_loss)
        stats = summarize(dists, labels, THRESHOLD, val_kinds)
        val_accuracies.append(stats['accuracy'])

        print(
            f"Epoch [{epoch+1}/{args.epochs}] | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {avg_val_loss:.4f} | "
            f"Val Acc: {stats['accuracy']:.3f} | AUC: {stats['auc']:.4f}"
            + (f" | AUC hard: {stats['auc_hard']:.4f}" if 'auc_hard' in stats else "")
            + f" | Dist+ {stats['mean_dist_pos']:.3f} | Dist- {stats['mean_dist_neg']:.3f}"
            f" | lr {optimizer.param_groups[0]['lr']:.1e}"
        )

        scheduler.step(avg_val_loss)

        if (epoch + 1) % 5 == 0 or epoch == args.epochs - 1:
            plot_distance_distributions(dists[labels == 1].tolist(), dists[labels == 0].tolist(), epoch + 1, THRESHOLD)

        if stats['auc'] > best['auc']:
            best = {'auc': stats['auc'], 'epoch': epoch + 1}
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # --- Calibrate on the best epoch and save ---
    print(f"\nbest epoch: {best['epoch']} (val AUC {best['auc']:.4f})")
    model.load_state_dict(best_state)
    dists, labels, _ = run_inference(model, val_loader, device)
    threshold = youden_threshold(labels, dists)
    val_stats = summarize(dists, labels, threshold, val_kinds)
    metrics = {'val': val_stats}

    strict_threshold = None
    if val_kinds is not None:
        hard_or_pos = np.isin(np.asarray(val_kinds), ['pos', 'hard'])
        if (np.asarray(val_kinds) == 'hard').any():
            strict_threshold = threshold_at_fpr(labels[hard_or_pos], dists[hard_or_pos], args.max_fpr_hard)
            metrics['val_strict'] = summarize(dists, labels, strict_threshold, val_kinds)

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    save_checkpoint(out_path, model, preprocess=preprocess, dataset=args.dataset, data_dirs=args.data_dir,
                    chars_file=args.chars_file, epoch=best['epoch'],
                    threshold=threshold, strict_threshold=strict_threshold, img_size=list(IMG_SIZE))
    print(f"saved → {out_path}")

    # --- Plots (best epoch, validation set) ---
    print(f"\ngenerating plots → {PLOTS_DIR}/")
    plot_loss_curves(train_losses, val_losses)
    plot_accuracy_curve(val_accuracies)
    plot_roc_curve(labels, dists)
    plot_distance_distributions(dists[labels == 1].tolist(), dists[labels == 0].tolist(), 'final', threshold)
    plot_confusion_matrix(labels, dists, threshold)

    # --- Held-out test sets (caches only) ---
    if args.dataset == 'cache':
        from kanji_comparator.data.etl_dataset import ETLPairsDataset
        for name in ('val_novel', 'test', 'test_novel'):
            ds = ETLPairsDataset(name, val_transform, data_dirs=args.data_dir, chars_file=args.chars_file)
            if len(ds) == 0:
                continue
            d, l, _ = run_inference(model, make_loader(ds, False, args.workers), device)
            metrics[name] = summarize(d, l, threshold, ds.pair_kinds)
            if strict_threshold is not None:
                metrics[f'{name}_strict'] = summarize(d, l, strict_threshold, ds.pair_kinds)

    print("\n--- Results (threshold calibrated on val: Youden) ---")
    for name, s in metrics.items():
        if not name.endswith('_strict'):
            print(format_summary(name, s))
    if strict_threshold is not None:
        print(f"\n--- Strict threshold (val hard-negative FPR <= {args.max_fpr_hard}) ---")
        for name, s in metrics.items():
            if name.endswith('_strict'):
                print(format_summary(name.replace('_strict', ''), s))

    os.makedirs(PLOTS_DIR, exist_ok=True)
    metrics_path = os.path.join(PLOTS_DIR, 'metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump({'best_epoch': best['epoch'], 'checkpoint': out_path, **metrics}, f, indent=2)
    print(f"\nmetrics → {metrics_path}")


if __name__ == '__main__':
    main()
