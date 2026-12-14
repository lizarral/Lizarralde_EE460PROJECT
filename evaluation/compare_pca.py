"""
Evaluation file that tests whether PCA preserves gesture classification when 
fewer features are used. Fits on training data and scores on test data only
"""
# import necessary libraries
import argparse
import json
from pathlib import Path
import sys
import time
import warnings

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# write appropriate paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
from gesture_classification.landmark_features import normalize_landmarks

# read annotated landmarks, convert every valid hand into 42 features
def load_split(root, split):
    records = json.loads((root / f'{split}.json').read_text())
    features, labels = [], []
    for record in records:
        vector = normalize_landmarks(record['landmarks'])
        if vector is None:
            continue
        vector = np.asarray(vector, dtype=np.float32).reshape(-1)
        if vector.shape != (42,) or not np.isfinite(vector).all():
            raise ValueError(f'{split}: expected 42 finite normalized features')
        features.append(vector)
        labels.append(record['label'])
    if not features:
        raise ValueError(f'No valid hands in {split}.json')
    return np.stack(features), np.asarray(labels), records


# verify that the training and test sets contain different people/images
def check_splits(train, test):
    for field in ('user_id', 'image_id'):
        if any(not record.get(field) for record in train + test):
            raise ValueError(f'Missing {field}; cannot verify split separation')
        if {r[field] for r in train} & {r[field] for r in test}:
            raise ValueError(f'Train/test overlap in {field}')


# copy classifier settings from a saved pipeline w/out reusing fitted weights
def get_classifier(path, expected_class):
    saved = joblib.load(path)
    if not isinstance(saved, Pipeline):
        raise ValueError(f'{path}: expected a saved scaler + classifier Pipeline')
    estimator = saved.steps[-1][1]
    if estimator.__class__.__name__ != expected_class:
        raise ValueError(f'{path}: expected {expected_class}')
    if expected_class == 'SVC' and estimator.kernel != 'rbf':
        raise ValueError('This experiment expects an RBF SVM')
    return clone(estimator)


# train both classifier families on identical samples + compare component counts
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', default='data/hagrid_subset/subset_40k')
    parser.add_argument('--svm', default='models/svm_3k.joblib')
    parser.add_argument('--logistic', default='models/logistic_3k.joblib')
    parser.add_argument('--samples-per-class', type=int, default=3000)
    parser.add_argument('--output', default='results/pca_comparisons')
    args = parser.parse_args()
    if args.samples_per_class < 1:
        parser.error('--samples-per-class must be positive')

    # (1) copy classifier settings and leave the saved models unchanged
    estimators = {
        'Logistic regression': get_classifier(PROJECT_ROOT / args.logistic, 'LogisticRegression'),
        'RBF SVM': get_classifier(PROJECT_ROOT / args.svm, 'SVC'),
    }
    # (2) load train/test landmarks and reject shared people or images
    root = PROJECT_ROOT / args.data
    X_train, y_train, train_records = load_split(root, 'train')
    X_test, y_test, test_records = load_split(root, 'test')
    check_splits(train_records, test_records)
    if set(y_train) != set(y_test):
        raise ValueError('Train and test gesture classes must match')

    # (3) use the same training samples for every experiment
    rng = np.random.default_rng(42)
    selected = []
    for label in np.unique(y_train):
        available = np.flatnonzero(y_train == label)
        selected.extend(rng.choice(available, min(args.samples_per_class, len(available)), replace=False))
    selected = np.asarray(selected)
    rng.shuffle(selected)
    X_train, y_train = X_train[selected], y_train[selected]
    if len(X_train) < 20:
        raise ValueError('At least 20 training examples are required for this experiment')

    # (4) train new PCA variants and a full-feature reference for each classifier
    output = PROJECT_ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    settings = [2, 5, 10, 20, None]
    for family, estimator in estimators.items():
        for count in settings:
            steps = [('scaler', StandardScaler())]
            if count:
                steps.append(('pca', PCA(n_components=count, svd_solver='full')))
            steps.append(('classifier', clone(estimator)))
            # pipeline fits scaling and PCA on training data only
            model = Pipeline(steps)
            start = time.perf_counter()
            with warnings.catch_warnings():
                warnings.simplefilter('error', ConvergenceWarning)
                model.fit(X_train, y_train)
            seconds = time.perf_counter() - start
            predictions = model.predict(X_test)
            explained = (float(model.named_steps['pca'].explained_variance_ratio_.sum())
                         if count else 1.0)
            row = {
                'classifier': family,
                'features_used': count if count else 42,
                'pca_used': bool(count),
                'train_hands': len(y_train),
                'test_hands': len(y_test),
                'accuracy': accuracy_score(y_test, predictions),
                'macro_f1': f1_score(y_test, predictions, average='macro', zero_division=0),
                'retained_variance': explained,
                'fit_seconds': seconds,
            }
            rows.append(row)


    # (5) plot test accuracy and macro F1, equally spaced categories keep the full-feature 
    # reference clearly separate
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for family, color in [('Logistic regression', '#00BFFF'), ('RBF SVM', '#FF1493')]:
        group = [row for row in rows if row['classifier'] == family]
        for ax, metric in zip(axes, ('macro_f1', 'accuracy')):
            ax.plot(range(5), [r[metric] for r in group], marker='o', color=color, label=family)
            ax.set_xticks(range(5), ['2', '5', '10', '20', '42\nNo PCA'])
            ax.set_ylim(0, 1.03)
            ax.set_xlabel('Number of input features / PCA components')
            ax.grid(alpha=0.2)
            ax.legend(loc='lower right')
    axes[0].set_ylabel('Test macro F1')
    axes[1].set_ylabel('Test accuracy')
    fig.tight_layout()
    fig.savefig(output / 'pca_performance.png', dpi=160)
    plt.close(fig)

    # (6) plot how much feature variation the PCA components retain
    group = rows[:5]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot([r['features_used'] for r in group if r['pca_used']],
            [r['retained_variance']*100 for r in group if r['pca_used']], marker='o', color='#8A2BE2')
    ax.set(xlabel='PCA components', ylabel='Training variance retained (%)', ylim=(0, 102))
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / 'pca_variance.png', dpi=160)
    plt.close(fig)

if __name__ == '__main__':
    main()