import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image, ImageOps
import argparse
import numpy as np
import os
from kanji_comparator.models.siamese_cnn import KanjiSiameseNetwork
from kanji_comparator.checkpoint import load_checkpoint, similarity_score
from kanji_comparator.preprocess import normalize_glyph
from kanji_comparator.config import *

LEGACY_SCORE_THRESHOLD = 0.6123  # Youden's J from the legacy model's ROC (AUC=0.983)


def load_image(path, transform, device, preprocess='normalize', debug=False, label='', img_size=64):
    if preprocess == 'normalize':
        # Same pipeline used for every training image (crop, centre, black on white).
        image = Image.fromarray(normalize_glyph(Image.open(path), size=img_size))
        mean_intensity, inverted = None, None
    else:
        image = Image.open(path).convert('L')
        mean_intensity = float(np.asarray(image).mean())
        inverted = mean_intensity <= 127
        if inverted:
            image = ImageOps.invert(image)

    if debug:
        os.makedirs(DEBUG_DIR, exist_ok=True)
        debug_path = os.path.join(DEBUG_DIR, f'debug_{label}.png')
        image.resize((img_size, img_size)).save(debug_path)
        detail = ('normalized' if mean_intensity is None else
                  f'mean intensity: {mean_intensity:.1f} | {"inverted" if inverted else "kept as-is"}')
        print(f'  [{label}] {detail} | saved → {debug_path}')

    return transform(image).unsqueeze(0).to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--img1',  type=str, required=True,  help='Reference kanji image')
    parser.add_argument('--img2',  type=str, required=True,  help='Handwritten kanji image')
    parser.add_argument('--model', type=str, default=LEGACY_MODEL_PATH)
    parser.add_argument('--strict', action='store_true',
                        help='Use the stricter threshold (low false accepts on similar kanji), if the checkpoint has one')
    parser.add_argument('--debug', action='store_true',
                        help=f'Save preprocessed images to {DEBUG_DIR}/debug_ref.png and debug_hw.png')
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
    model = KanjiSiameseNetwork(img_size).to(device)
    model.load_state_dict(state)
    model.eval()
    preprocess = meta.get('preprocess', 'legacy')
    if args.strict and meta.get('strict_threshold') is not None:
        THRESHOLD = 1 / (1 + meta['strict_threshold'])
    elif meta.get('threshold') is not None:
        THRESHOLD = 1 / (1 + meta['threshold'])   # stored as a distance; score = 1 / (1 + distance)
    else:
        THRESHOLD = LEGACY_SCORE_THRESHOLD
    print(f'Preprocessing: {preprocess} | {img_size}px | score threshold: {THRESHOLD:.4f}')

    if args.debug:
        print('\nPreprocessing debug:')
    img1 = load_image(args.img1, transform, device, preprocess, debug=args.debug, label='ref', img_size=img_size)
    img2 = load_image(args.img2, transform, device, preprocess, debug=args.debug, label='hw', img_size=img_size)

    with torch.no_grad():
        out1, out2 = model(img1, img2)
        distance = F.pairwise_distance(out1, out2).item()
        score = similarity_score(out1, out2)

    print(f'\nDistance:         {distance:.4f}')
    print(f'\nSimilarity Score: {score:.3f}  (threshold > {THRESHOLD})')
    print(f'Result:           {"ACCEPTED ✅" if score > THRESHOLD else "TRY AGAIN ❌"}')

    if args.debug:
        print(f'\nOpen {DEBUG_DIR}/debug_ref.png and debug_hw.png to verify the model sees')
        print('black strokes on a white background for both images.')


if __name__ == "__main__":
    main()
