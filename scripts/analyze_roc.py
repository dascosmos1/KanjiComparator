"""
Run ROC analysis on a saved model without retraining.

  python scripts/analyze_roc.py                                                    # legacy model + data
  python scripts/analyze_roc.py --model outputs/checkpoints/kanji_model_etl.pt --dataset cache --split test
  python scripts/analyze_roc.py --model outputs/checkpoints/kanji_model_etl.pt --dataset cache \
      --data-dir data/processed/etl --split test
"""
import argparse
import os
import numpy as np
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms

from kanji_comparator.config import *
from kanji_comparator.models.siamese_cnn import KanjiSiameseNetwork
from kanji_comparator.checkpoint import load_checkpoint
from kanji_comparator.metrics import format_summary, run_inference, summarize
from kanji_comparator.visualize import plot_roc_curve, plot_distance_distributions, plot_confusion_matrix

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=LEGACY_MODEL_PATH)
    parser.add_argument('--dataset', choices=['legacy', 'cache', 'etl'], default='legacy')
    parser.add_argument('--data-dir', nargs='+', default=None,
                        help="Cache folder(s); default: the ones the checkpoint was trained on")
    parser.add_argument('--split', default='val',
                        choices=['val', 'val_novel', 'test', 'test_novel'], help='Split to analyse (cache datasets)')
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"Using device: {device}")

    state, meta = load_checkpoint(args.model, device)
    img_size = meta.get('img_size', [64, 64])[0]       # checkpoints without meta are 64 px
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    print("Loading dataset...")
    kinds = None
    if args.dataset == 'legacy':
        from kanji_comparator.data.legacy_dataset import KanjiPairsDataset
        full_dataset = KanjiPairsDataset(DATA_PATH, transform=transform)
        train_size = int(0.7 * len(full_dataset))
        val_size = len(full_dataset) - train_size
        _, dataset = random_split(full_dataset, [train_size, val_size],
                                  generator=torch.Generator().manual_seed(SPLIT_SEED))
    else:
        from kanji_comparator.data.etl_dataset import ETLPairsDataset
        # Checkpoints store the cache folders they were trained on; skip any that no longer exist
        # (e.g. trained before the data/ reorganisation) and fall back to the default caches.
        data_dirs = (args.data_dir or [d for d in meta.get('data_dirs') or [] if os.path.isdir(d)]
                     or [d for d in (ETL_DIR, SYNTH_DIR) if os.path.isdir(d)])
        print(f"caches: {', '.join(data_dirs)}")
        dataset = ETLPairsDataset(args.split, transform, data_dirs=data_dirs,
                                  chars_file=meta.get('chars_file'), img_size=img_size)
        kinds = dataset.pair_kinds
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4, persistent_workers=True)

    print("Loading model...")
    model = KanjiSiameseNetwork(img_size).to(device)
    model.load_state_dict(state)

    print("Running inference...")
    all_distances, all_labels, _ = run_inference(model, loader, device)
    pos_dists = all_distances[all_labels == 1]
    neg_dists = all_distances[all_labels == 0]

    print(f"\n{'Val' if args.dataset == 'legacy' else args.split} set: {len(all_distances)} pairs")
    print(f"  Dist+ mean (same kanji):  {np.mean(pos_dists):.4f}")
    print(f"  Dist- mean (diff kanji):  {np.mean(neg_dists):.4f}")
    print(f"  Decision midpoint:        {(np.mean(pos_dists) + np.mean(neg_dists)) / 2:.4f}")

    roc = plot_roc_curve(all_labels, all_distances)
    plot_distance_distributions(pos_dists.tolist(), neg_dists.tolist(), epoch='final')
    plot_confusion_matrix(all_labels, all_distances, threshold=roc['opt_distance'])

    print("\n--- ROC Curve Analysis ---")
    print(f"  AUC:                        {roc['auc']:.4f}")
    print(f"  Optimal distance threshold: {roc['opt_distance']:.4f}")
    print(f"  Optimal similarity score:   {roc['opt_sim_score']:.4f}")
    print(f"  TPR at optimal point:       {roc['opt_tpr']:.4f}  (correctly accepted same-kanji pairs)")
    print(f"  FPR at optimal point:       {roc['opt_fpr']:.4f}  (incorrectly accepted different-kanji pairs)")

    if meta.get('threshold') is not None:
        print("\n--- At the checkpoint's calibrated threshold ---")
        print(format_summary(args.split, summarize(all_distances, all_labels, meta['threshold'], kinds)))
    print(f"\nPlots saved to {PLOTS_DIR}/")
