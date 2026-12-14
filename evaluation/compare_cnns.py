"""
This file compares the four different CNNs on test crops (the images zoomed into the hand),
generates plots on the landmark error, the macro f1 score of the complete CNN-SVM model, and
the confusion matrices of the full CNN-SVM pipeline when the CNN is...
- trained on 5k images: MODEL 1
- trained on 30k images: MODEL 2
- trained on 30k augmented images: MODEL 3
- trained on 30k augmented images and agent-tuned settings: MODEL 4
"""

# import libraries
import json
from pathlib import Path
import sys

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay, f1_score

# define paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from landmark_detection.cnn_model import LandmarkCNN
from gesture_classification.landmark_features import normalize_landmarks
DATA_DIR = PROJECT_ROOT / 'data' / 'hagrid_subset' / 'subset_40k'
SVM_FILE = PROJECT_ROOT / 'models' / 'svm_6k.joblib'
OUTPUT_DIR = PROJECT_ROOT / 'results' / 'cnn_comparisons'
BATCH_SIZE = 32

# define the four different models
MODEL_FILES = {
    '5k training': 'models/cnn_7k/cnn_best.pt',
    '30k training': 'models/cnn_40k/cnn_best.pt',
    '30k training, augmentation': 'models/cnn_40k_augmented/cnn_best.pt',
    '30k training, agent-tuned settings': 'models/agent_run_01/trial_01/model/cnn_best.pt',
}

# function that loads the models
def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint.get('model_config')
    if config:
        model = LandmarkCNN(**config)
    else:
        model = LandmarkCNN()
    model.load_state_dict(checkpoint['model_state_dict'])
    return model.eval()

# load unaugmented RGB images + their annotated coordinates in small batches
def batches(records, root, batch_size):
    for start in range(0, len(records), batch_size):
        group = records[start:start + batch_size]
        images, targets = [], []
        for record in group:
            with Image.open(root / record['file']) as source:
                image = source.convert('RGB')
                if image.size != (128, 128):
                    raise ValueError(f"Expected 128x128 crop: {record['file']}")
                pixels = np.asarray(image, dtype=np.float32) / 255.0
            points = np.asarray(record['landmarks'], dtype=np.float32)
            if points.shape != (21, 2) or not np.isfinite(points).all():
                raise ValueError(f"Invalid target landmarks: {record['file']}")
            images.append(pixels.transpose(2, 0, 1).copy())
            targets.append(points)
        yield torch.from_numpy(np.stack(images)), np.stack(targets), group

# apply the same saved classifier to each CNNs normalized predictions.
def classify(points, classifier):
    labels = []
    invalid = 0
    for hand in points:
        features = normalize_landmarks(hand)
        if features is None:
            labels.append('__invalid__')
            invalid += 1
        else:
            labels.append(str(classifier.predict(features.reshape(1, 42))[0]))
    return labels, invalid

# evaluate every supplied checkpoint w/out retraining or changing the SVM
def main():
    # (1) load each CNN using the prev model paths
    if BATCH_SIZE < 1:
        raise ValueError('BATCH_SIZE must be positive')
    models = [
        (name, load_model(PROJECT_ROOT / path))
        for name, path in MODEL_FILES.items()
    ]
    if not models:
        raise ValueError('Add at least one checkpoint to MODEL_FILES')
    # (2) load the same test annotations + fixed SVM for all CNNs
    root = DATA_DIR
    records = json.loads((root / 'test.json').read_text())
    classes = sorted({r['label'] for r in records})
    classifier = joblib.load(SVM_FILE)
    if set(classes) != set(classifier.classes_):
        raise ValueError('Classifier classes do not match test labels')
    # (3) evaluate each CNN on unaugmented test crops
    output = OUTPUT_DIR
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for number, (name, model) in enumerate(models, 1):
        actual, predicted = [], []
        total_pixels, total_invalid = 0.0, 0
        for images, targets, group in batches(records, root, BATCH_SIZE):
            with torch.inference_mode():
                points = model(images).reshape(-1, 21, 2).numpy()
            if not np.isfinite(points).all():
                raise ValueError(f'{name}: non-finite CNN predictions')
            errors = np.linalg.norm(points - targets, axis=2).mean(axis=1) * 128
            labels, invalid = classify(points, classifier)
            total_invalid += invalid
            total_pixels += float(errors.sum())
            actual.extend(r['label'] for r in group)
            predicted.extend(labels)

        row = dict(model=name, test_hands=len(records),
                   landmark_error_px=total_pixels / len(records),
                   accuracy=accuracy_score(actual, predicted),
                   macro_f1=f1_score(actual, predicted, labels=classes, average='macro', zero_division=0),
                   invalid_landmarks=total_invalid)
        rows.append(row)
        prefix = f'model_{number:02d}'
        # invalid features remain incorrect predictions rather than being dropped
        matrix_labels = classes + (['__invalid__'] if total_invalid else [])
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(confusion_matrix(actual, predicted, labels=matrix_labels), display_labels=matrix_labels).plot(ax=ax, colorbar=False, xticks_rotation=30)
        ax.set_title(f'{name}: CNN + fixed classifier — test')
        fig.tight_layout()
        fig.savefig(output / f'{prefix}_confusion.png', dpi=160)
        plt.close(fig)
    # (4) plot landmark error and gesture macro F1 for every CNN
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#00BFFF', '#FF1493', '#8A2BE2', '#20B2AA']
    for ax, key, title in zip(axes, ('landmark_error_px', 'macro_f1'), ('Test landmark error '
    '(pixels, lower is better)', 'Full pipeline test macro F1 (higher is better)')):
        bars = ax.bar([r['model'] for r in rows], [r[key] for r in rows], color=[colors[i % 4] for i in range(len(rows))])
        ax.bar_label(bars, fmt='%.2f' if key == 'landmark_error_px' else '%.4f', padding=3)
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis='x', rotation=20)
        if key == 'macro_f1':
            ax.set_ylim(0, 1.08)
        else:
            ax.set_ylim(0, max(r[key] for r in rows) * 1.2 + 0.01)
    fig.tight_layout()
    fig.savefig(output / 'cnn_comparison.png', dpi=160)
    plt.close(fig)

if __name__ == '__main__':
    main()
