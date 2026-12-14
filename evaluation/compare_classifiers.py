"""
This file compares the three RBF SVM and logistic regression classifiers 
(1, 3, and 6K training inputs) on landmarks from the testing split. 
"""
# import libraries
import argparse
import json
from pathlib import Path
import sys
import time

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    ConfusionMatrixDisplay, f1_score,
)

# define required paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from gesture_classification.landmark_features import normalize_landmarks

# refer to the six different models
MODEL_FILES = [
    'logistic_1k.joblib', 'logistic_3k.joblib', 'logistic_6k.joblib',
    'svm_1k.joblib', 'svm_3k.joblib', 'svm_6k.joblib',
]

# read each test hand and apply the same normalization used in training
def load_features(data_dir):
    records = json.loads((data_dir / 'test.json').read_text())
    features, labels = [], []
    skipped = 0
    for record in records:
        vector = normalize_landmarks(record['landmarks'])
        if vector is None:
            skipped += 1
            continue
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape != (42,) or not np.isfinite(vector).all():
            raise ValueError('Normalization must return 42 finite features.')
        features.append(vector)
        labels.append(record['label'])
    if not features:
        raise ValueError('No valid test hands found.')
    return np.stack(features), np.asarray(labels)

# compare saved predictions + prediction times without fitting any model
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/hagrid_subset/subset_40k')
    parser.add_argument('--models', default='models')
    parser.add_argument('--output', default='results/classifier_comparisons')
    args = parser.parse_args()

    # (1) load the same test landmarks and the six saved pipelines
    paths = [PROJECT_ROOT / args.models / name for name in MODEL_FILES]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError('Missing saved models:\n' + '\n'.join(missing))
    X_test, y_test = load_features(PROJECT_ROOT / args.data)
    classes = np.unique(y_test)
    models = []
    for path in paths:
        model = joblib.load(path)
        if set(model.classes_) != set(classes):
            raise ValueError(f'{path.name}: model classes differ from test labels.')
        if getattr(model, 'n_features_in_', 42) != 42:
            raise ValueError(f'{path.name}: expected a model trained on 42 features.')
        # saved pipelines already contain their fitted StandardScaler
        if not hasattr(model, 'named_steps') or not any(
            step.__class__.__name__ == 'StandardScaler' for step in model.named_steps.values()
        ):
            raise ValueError(f'{path.name}: expected the saved scaler + classifier Pipeline. Do not fit a scaler on test data.')
        models.append((path, model))

    # (2) save test plots separately from earlier validation plots
    output = PROJECT_ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    # (3) predict with each saved model
    for path, model in models:
        predictions = model.predict(X_test)
        durations = []
        for _ in range(3):
            start = time.perf_counter()
            model.predict(X_test)
            durations.append(time.perf_counter() - start)
        seconds = float(np.median(durations))
        row = {
            'model': path.stem,
            'test_hands': len(y_test),
            'accuracy': accuracy_score(y_test, predictions),
            'macro_f1': f1_score(y_test, predictions, average='macro', zero_division=0),
            'batch_predict_seconds': seconds,
            'average_ms_per_hand': seconds * 1000 / len(y_test),
        }
        rows.append(row)
        # save a confusion-matrix plot showing which gestures were confused
        fig, ax = plt.subplots(figsize=(7, 6))
        ConfusionMatrixDisplay(
            confusion_matrix(y_test, predictions, labels=classes),
            display_labels=classes,
        ).plot(ax=ax, colorbar=False, xticks_rotation=30)
        ax.set_title(f'{path.stem}: annotated-landmark test')
        fig.tight_layout()
        fig.savefig(output / f'{path.stem}_confusion.png', dpi=150)
        plt.close(fig)
    # (4) compare the two classifier families at the three training sample sizes
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    positions = np.arange(3)
    for family, offset, color in [('logistic', -0.19, '#00BFFF'), ('svm', 0.19, '#FF1493')]:
        family_rows = [next(row for row in rows if row['model'] == f'{family}_{size}k') for size in (1, 3, 6)]
        for ax, metric in zip(axes, ('accuracy', 'macro_f1')):
            bars = ax.bar(positions + offset, [row[metric] for row in family_rows],
                          width=0.38, color=color, label=family.upper() if family == 'svm' else 'Logistic regression')
            ax.bar_label(bars, fmt='%.4f', padding=3, fontsize=8)
    for ax, title in zip(axes, ('Test accuracy', 'Test macro F1')):
        ax.set_xticks(positions, ['1k', '3k', '6k'])
        ax.set_xlabel('Training hands per class (from model filenames)')
        ax.set_ylim(0, 1.14)
        ax.set_title(title)
        ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(output / 'classifier_comparison.png', dpi=160)
    plt.close(fig)

if __name__ == '__main__':
    main()