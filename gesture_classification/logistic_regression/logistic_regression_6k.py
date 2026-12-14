"""
This file trains the logistic regression gesture classifier with 6000 training images
"""
# import necessary libraries
from pathlib import Path
import json
import sys    # in order for python to also search for imports within parent folder
import joblib # saves trained scaler + logistic regression pipeline 
import numpy as np
# scikit.learn – for different ML tools useful for classification!
from sklearn.metrics import classification_report, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# find landmark_features.py in the parent classification folder :)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from landmark_features import normalize_landmarks

# specify the different paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / 'data' / 'hagrid_subset' / 'subset_40k'
MODEL_DIR = PROJECT_ROOT / 'models'

# function that takes a split as input (training, validation, or testing) 
def load_crop_features(split):
    # open corresponding .json file and load the list of hand annotations
    with (DATA_DIR / f'{split}.json').open() as file:
        records = json.load(file)
    # containers for features and labels
    features = []
    labels = []
    # this is like looping thru each hand, looking at its respective annotations
    for record in records:
        # take the hand's landmarks and normalize them
        vector = normalize_landmarks(record['landmarks']) # vector is a 42-number array 
        if vector is None:             # when hand-landmarks are invalid
            continue
        features.append(vector)        # append each hand's vector (size is (total_hands,42))
        labels.append(record['label']) # append the correct gesture (size is (total_hands,))
    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(labels, dtype=str),
    )

def main():
    # (1) load training and validation data
    # where X = 42 landmarks and y = correct gesture
    X_train, y_train = load_crop_features('train')
    X_val, y_val = load_crop_features('val')

    # (2) limit number of hand samples used per class
    sample_size = 6000              # selecting up to 6k hands per gesture
    rng = np.random.default_rng(42) # since we're not necessarily using all the data
    selected_indices = []

    # (3) loop thru each gesture label
    for label in np.unique(y_train):
        class_indices = np.flatnonzero(y_train == label) # find row #s belonging to that gesture
        chosen = rng.choice(class_indices, size = min(sample_size, len(class_indices)), 
                            replace = False)             # randomly choose a subset of these
        selected_indices.extend(chosen)                  # add selected rows to training list
    selected_indices = np.asarray(selected_indices)      # turn these into NumPy array

    # now we can officially create training data
    X_train = X_train[selected_indices]
    y_train = y_train[selected_indices]
    print(f'Training subset: {X_train.shape}', flush=True)
    print(np.unique(y_train, return_counts=True))

    best_model = None
    best_score = -1.0 # s.t. first f1 score (bet 0-1) beats this
    best_settings = None

    # (4) try small selection of logistic regression settings
    for C in (0.1, 1, 10):
        model = Pipeline([
            ('scaler', StandardScaler()), # standarizes the 42 features
            ('logistic', LogisticRegression(
                C=C,
                solver='lbfgs',
                max_iter=2000,
                class_weight='balanced',
            )),
        ])

        # (5) fit both the scaler and SVM with training data only
        model.fit(X_train, y_train)

        # (6) perform validation
        predictions = model.predict(X_val)
        score = f1_score(
            y_val, predictions,
            average='macro',
            zero_division=0,
        )
        print(f'C={C}: validation macro F1={score:.4f}')

        if score > best_score:
            best_model = model
            best_score = score
            best_settings = {'C': C}

    print(f'\nBest settings: {best_settings}')
    print(classification_report(y_val, best_model.predict(X_val), zero_division = 0))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODEL_DIR / 'logistic_6k.joblib'
    joblib.dump(best_model, model_path)
    print(f'Saved model to {model_path}')

if __name__ == '__main__':
    main()