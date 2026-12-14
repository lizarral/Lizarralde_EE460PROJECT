"""
This file trains the CNN with the help of an AI agent thru OpenRouter. The agent 
reviews previous validation results + suggests settings for the next training run, 
such as learning rate, brightness, and contrast augmentation. The script trains the 
CNN, evaluates it, and sends the results back to the agent, which decides whether 
to try another configuration or stop.

The number of trials and overall experiment time are limited by
--max-trials and --budget-minutes!
"""
# import required libraries
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import ssl
import subprocess
import sys
import time
from datetime import datetime, timezone
from urllib.error import HTTPError
from urllib.request import Request, urlopen

# these are the allowed settings that the agentic layer will optimize
SPACE = {
    'learning_rate': [0.0003, 0.001, 0.003],
    'brightness': [0.0, 0.1, 0.2, 0.3],
    'contrast': [0.0, 0.1, 0.2, 0.3],
}

# save settings or results as JSON using a temporary file
def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False))
    temporary.replace(path)

# load JSON file into Python data
def read_json(path):
    return json.loads(path.read_text())

# create a file fingerprint to record which version was used
def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()

# resolve path + ensure it stays inside the specified folder
def relative_path(root, value):
    path = (root / value).resolve()
    path.relative_to(root)
    return path

# check training/validation records, image-file existence, class names, ID overlap
def inspect_data(data_dir):
    splits = {}
    counts = {}
    for split in ('train', 'val'):
        records = read_json(data_dir / f'{split}.json')
        if not isinstance(records, list) or not records:
            raise ValueError(f'{split}.json must contain a nonempty list.')
        counts[split] = {}
        keys = set()
        for record in records:
            for field in ('file', 'label', 'landmarks', 'user_id', 'image_id'):
                if field not in record:
                    raise ValueError(f'Missing {field} in {split}.json')
            if not record['user_id'] or not record['image_id']:
                raise ValueError('Empty user or image identity.')
            if record['file'] in keys:
                raise ValueError(f'Duplicate crop in {split}: {record["file"]}')
            keys.add(record['file'])
            image = relative_path(data_dir.resolve(), record['file'])
            if not image.is_file():
                raise FileNotFoundError(image)
            label = record['label']
            counts[split][label] = counts[split].get(label, 0) + 1
        splits[split] = records
    for field in ('user_id', 'image_id'):
        overlap = {r[field] for r in splits['train']} & {
            r[field] for r in splits['val']
        }
        if overlap:
            raise ValueError(f'Train/validation overlap: {field}.')
    if set(counts['train']) != set(counts['val']):
        raise ValueError('Training and validation class sets differ.')
    return counts

# check that agent chooses an allowed action and a new + valid configuration
def validate_decision(decision, tried):
    if not isinstance(decision, dict):
        raise ValueError('Decision must be a JSON object.')
    if not isinstance(decision.get('reason'), str) or not decision['reason'].strip():
        raise ValueError('A nonempty brief reason is required.')
    action = decision.get('action')
    if action == 'stop':
        if set(decision) != {'action', 'reason'}:
            raise ValueError('Stop accepts only action and reason.')
        return
    if action != 'train' or set(decision) != {'action', 'reason', 'config'}:
        raise ValueError('Expected action=train, reason, and config.')
    config = decision['config']
    if not isinstance(config, dict) or set(config) != set(SPACE):
        raise ValueError('Config must contain exactly the allowed three fields.')
    for key, choices in SPACE.items():
        value = config[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f'{key} must be a finite number.')
        if value not in choices:
            raise ValueError(f'{key} must be one of {choices}.')
    if any(config == previous for previous in tried):
        raise ValueError('Configuration was already evaluated.')

# convert agent response text into a Python decision dictionary
def decode_decision(content):
    if not isinstance(content, str):
        raise ValueError('The API returned no text decision.')
    content = content.strip()
    if content.startswith('```') and content.endswith('```'):
        content = '\n'.join(content.splitlines()[1:-1])
    return json.loads(content)

# ask hosted language model to propose an experiment or stop based on prior results
def request_decision(history, tried, round_dir, deadline):
    import certifi

    model = os.environ.get('OPENROUTER_MODEL', 'openrouter/free')
    if model != 'openrouter/free' and not model.endswith(':free'):
        raise ValueError('This controller permits only free model IDs.')
    base = os.environ.get('OPENROUTER_BASE_URL', 'https://openrouter.ai/api/v1').rstrip('/')
    if base != 'https://openrouter.ai/api/v1':
        raise ValueError('Set OPENROUTER_BASE_URL=https://openrouter.ai/api/v1')
    key = os.environ.get('OPENROUTER_API_KEY')
    if not key:
        raise ValueError('Set OPENROUTER_API_KEY in this terminal first.')

    prompt = {
        'task': 'Choose one CNN experiment or stop based on previous measured results.',
        'objective': 'Maximize validation macro_f1 from the CNN plus the fixed SVM.',
        'allowed_values': SPACE,
        'history': history,
        'instructions': [
            'Use loss curves to form a brief, testable justification.',
            'Never invent measurements or claim guaranteed improvements.',
            'Keep dataset, architecture, seed, batch size and epoch budget fixed.',
            'Do not repeat a configuration. Do not use test data.',
            'Brightness/contrast augmentation changes appearance, not geometry.',
            'Prefer one change at a time when useful; you may stop if justified.',
        ],
        'train_response': {
            'action': 'train', 'reason': 'Brief explanation based on history.',
            'config': {'learning_rate': 0.0003, 'brightness': 0.2, 'contrast': 0.2},
        },
        'stop_response': {'action': 'stop', 'reason': 'Brief explanation.'},
    }
    messages = [
        {'role': 'system', 'content': 'You are an ML experiment planner. Return only one JSON object, without Markdown or additional text.'},
        {'role': 'user', 'content': json.dumps(prompt, allow_nan=False)},
    ]

    for attempt in range(2):
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('Experiment budget exhausted.')
        payload = {'model': model, 'messages': messages, 'max_tokens': 3000}
        save_json(round_dir / f'request_{attempt + 1}.json', payload)
        request = Request(
            base + '/chat/completions',
            data=json.dumps(payload).encode(),
            headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
            method='POST',
        )
        try:
            with urlopen(request, timeout=min(120, remaining),
                         context=ssl.create_default_context(cafile=certifi.where())) as response:
                result = json.load(response)
        except HTTPError as error:

            save_json(round_dir / f'http_error_{attempt + 1}.json', {
                'status': error.code, 'message': error.read().decode(errors='replace'),
            })
            if error.code in (429, 500, 502, 503) and attempt == 0:
                time.sleep(min(5, max(0, deadline - time.monotonic())))
                continue
            raise RuntimeError(f'OpenRouter HTTP {error.code}; see the run log.') from None
        save_json(round_dir / f'response_{attempt + 1}.json', result)
        try:
            if result.get('error'):
                raise ValueError('API returned an error instead of a decision.')
            content = result['choices'][0]['message']['content']
            decision = decode_decision(content)
            validate_decision(decision, tried)
        except (KeyError, IndexError, TypeError, ValueError) as error:
            if attempt == 1:
                raise ValueError(f'Agent returned two unusable decisions: {error}') from None
            messages.append({'role': 'user', 'content': f'Your previous response was unusable: {error}. Return a corrected JSON decision following the schema and allowed values.'})
            continue
        decision['served_model'] = result.get('model', 'unknown')
        save_json(round_dir / 'decision.json', decision)
        return decision
    raise RuntimeError('No valid agent decision received.')

# run training or evaluation w a time limit and save its console output
def run_process(command, log_path, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('Experiment budget exhausted.')
    with log_path.open('w') as log:
        try:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=remaining)
        except subprocess.TimeoutExpired:
            raise TimeoutError('Process stopped at budget limit; completed checkpoints remain saved.') from None
        except subprocess.CalledProcessError:
            raise RuntimeError(f'Process failed; inspect {log_path}') from None

# evaluate CNN landmarks and fixed-SVM gestures on the validation images
def evaluate_worker(root, args):
    import joblib
    import numpy as np
    from PIL import Image
    import torch
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

    sys.path.insert(0, str(root))
    sys.path.insert(0, str(root / 'landmark_detection'))
    from cnn_model import LandmarkCNN
    from gesture_classification.landmark_features import normalize_landmarks

    checkpoint = torch.load(relative_path(root, args.evaluate_checkpoint),
                            map_location='cpu', weights_only=True)
    if checkpoint.get('image_size', 128) != 128:
        raise ValueError('Expected a 128x128 landmark model.')
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')
    model = LandmarkCNN()
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device).eval()
    svm = joblib.load(relative_path(root, args.svm))
    data_dir = relative_path(root, args.data)
    records = read_json(data_dir / 'val.json')
    classes = svm.classes_.tolist()
    if set(classes) != {r['label'] for r in records}:
        raise ValueError('SVM and validation classes differ.')
    actual, predicted = [], []
    distance_sum = 0.0
    for start in range(0, len(records), 32):
        batch = records[start:start + 32]
        images, targets = [], []
        for record in batch:
            with Image.open(relative_path(data_dir, record['file'])) as source:
                image = source.convert('RGB')
                if image.size != (128, 128):
                    raise ValueError('Unexpected crop size.')
                images.append((np.asarray(image, dtype=np.float32) / 255).transpose(2, 0, 1))
            targets.append(record['landmarks'])
        with torch.inference_mode():
            points = model(torch.from_numpy(np.stack(images)).to(device)).reshape(-1, 21, 2).cpu().numpy()
        target_array = np.asarray(targets, dtype=np.float32)
        if target_array.shape != points.shape or not np.isfinite(target_array).all():
            raise ValueError('Invalid validation target landmarks.')
        vectors = [normalize_landmarks(hand) for hand in points]
        if any(vector is None for vector in vectors):
            raise ValueError('Invalid CNN landmark output; trial cannot silently skip examples.')
        predicted.extend(svm.predict(np.asarray(vectors)).tolist())
        actual.extend(r['label'] for r in batch)
        distance_sum += float(np.linalg.norm((points - target_array) * 128, axis=2).mean(axis=1).sum())
    metrics = {
        'samples': len(actual), 'accuracy': float(accuracy_score(actual, predicted)),
        'macro_f1': float(f1_score(actual, predicted, labels=classes, average='macro', zero_division=0)),
        'landmark_error_px': distance_sum / len(actual), 'class_order': classes,
        'confusion_matrix': confusion_matrix(actual, predicted, labels=classes).tolist(),
        'classification_report': classification_report(actual, predicted, labels=classes, output_dict=True, zero_division=0),
    }
    save_json(relative_path(root, args.metrics_output), metrics)

# coordinate baseline evaluation, agent decisions, training trials, and winner selection
def controller(root, args):
    for value in (args.data, args.baseline, args.svm, args.output):
        relative_path(root, value)
    train_script = root / 'landmark_detection' / 'cnn_train.py'
    model_script = root / 'landmark_detection' / 'cnn_model.py'
    feature_script = root / 'gesture_classification' / 'landmark_features.py'
    for path in (train_script, model_script, feature_script,
                 relative_path(root, args.baseline), relative_path(root, args.svm)):
        if not path.is_file():
            raise FileNotFoundError(path)

    help_result = subprocess.run([sys.executable, str(train_script), '--help'],
                                 capture_output=True, text=True, timeout=60)
    required = ('--data', '--output', '--epochs', '--batch-size', '--learning-rate',
                '--brightness', '--contrast', '--patience', '--seed')
    if help_result.returncode or any(flag not in help_result.stdout for flag in required):
        raise ValueError('cnn_train.py does not expose the expected CLI, or its imports failed. Run it with --help to inspect the error.')
    data_dir = relative_path(root, args.data)
    counts = inspect_data(data_dir)
    print('Data checked:', counts, flush=True)
    if args.check_only:
        print('Preflight passed. No API calls or training were performed.')
        return
    if not os.environ.get('OPENROUTER_API_KEY'):
        raise ValueError('Set OPENROUTER_API_KEY in this terminal before running.')
    model_id = os.environ.get('OPENROUTER_MODEL', 'openrouter/free')
    if model_id != 'openrouter/free' and not model_id.endswith(':free'):
        raise ValueError('Set OPENROUTER_MODEL to openrouter/free or a :free model.')
    output = relative_path(root, args.output)
    output.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + args.budget_minutes * 60
    history = []
    state = {'status': 'running', 'history': history, 'decisions': [],
             'selection_metric': 'validation CNN+SVM macro_f1',
             'requested_agent_model': model_id, 'max_new_trials': args.max_trials,
             'fixed_training_settings': {'epochs': args.epochs, 'batch_size': args.batch_size,
                                         'patience': args.patience, 'seed': args.seed},
             'class_counts': counts}
    files = [data_dir / 'train.json', data_dir / 'val.json',
             relative_path(root, args.baseline), relative_path(root, args.svm),
             train_script, model_script, feature_script]
    state['sha256'] = {str(p.relative_to(root)): digest(p) for p in files}

    # save current experiment log
    def persist():
        save_json(output / 'experiment_log.json', state)

    # run the evaluation worker and load its reported metrics
    def evaluate(checkpoint, folder):
        metrics = folder / 'validation_metrics.json'
        command = [sys.executable, '-u', str(Path(__file__).resolve()),
                   '--project-root', str(root), '--data', args.data, '--svm', args.svm,
                   '--evaluate-checkpoint', checkpoint,
                   '--metrics-output', str(metrics.relative_to(root))]
        run_process(command, folder / 'evaluation.log', deadline)
        return read_json(metrics)

    # package a checkpoint, metrics, settings + available training history together
    def entry(name, checkpoint, metrics, config):
        folder = relative_path(root, checkpoint).parent
        curve = folder / 'cnn_history.json'
        return {'name': name, 'checkpoint': checkpoint, 'metrics': metrics,
                'config': config, 'training_curve': read_json(curve) if curve.exists() else []}

    persist()
    try:
        print('Evaluating existing baseline (no retraining)...', flush=True)
        baseline_config_path = relative_path(root, args.baseline).parent / 'config.json'
        baseline_config = read_json(baseline_config_path) if baseline_config_path.exists() else None
        history.append(entry('baseline', args.baseline, evaluate(args.baseline, output), baseline_config))
        tried = []
        if baseline_config and all(k in baseline_config for k in SPACE):
            tried.append({k: baseline_config[k] for k in SPACE})
        persist()
        for number in range(1, args.max_trials + 1):
            folder = output / f'trial_{number:02d}'
            folder.mkdir()
            print(f'Asking agent for decision {number}...', flush=True)
            decision = request_decision(history, tried, folder, deadline)
            state['decisions'].append(decision)
            persist()
            print('Agent:', decision['reason'], flush=True)
            print('Served model:', decision['served_model'], flush=True)
            if decision['action'] == 'stop':
                state['stop_reason'] = 'Agent chose to stop.'
                break
            config = decision['config']
            tried.append(config)
            model_folder = folder / 'model'
            command = [sys.executable, '-u', str(train_script), '--data', args.data,
                       '--output', str(model_folder.relative_to(root)), '--epochs', str(args.epochs),
                       '--batch-size', str(args.batch_size), '--patience', str(args.patience),
                       '--seed', str(args.seed)]
            for key, value in config.items():
                command.extend(['--' + key.replace('_', '-'), str(value)])
            print(f'Training {config}. Progress log: {folder / "training.log"}', flush=True)
            run_process(command, folder / 'training.log', deadline)
            checkpoint = str((model_folder / 'cnn_best.pt').relative_to(root))
            metrics = evaluate(checkpoint, folder)
            actual_config = read_json(model_folder / 'config.json')
            history.append(entry(f'trial_{number:02d}', checkpoint, metrics, actual_config))
            persist()
            print(f'Validation macro F1={metrics["macro_f1"]:.4f}; landmark error={metrics["landmark_error_px"]:.2f}px', flush=True)
        state['status'] = 'completed'
    except Exception as error:
        state['status'] = 'stopped_with_error'
        state['error'] = str(error)
        raise
    finally:
        if history:

            winner = max(history, key=lambda row: row['metrics']['macro_f1'])
            state['selected'] = {'name': winner['name'], 'checkpoint': winner['checkpoint'],
                                 'macro_f1': winner['metrics']['macro_f1']}
            save_json(output / 'selected_model.json', state['selected'])
            print('Best evaluated checkpoint:', state['selected'], flush=True)
        persist()
    print('Finished. Baseline was not overwritten. Test split was not used.')


# read terminal options + start either the controller or evaluation worker
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--data', default='data/hagrid_subset/subset_40k')
    parser.add_argument('--baseline', default='models/cnn_40k_augmented/cnn_best.pt')
    parser.add_argument('--svm', default='models/svm_6k.joblib')
    parser.add_argument('--output', default='models/agent_' + datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S'))
    parser.add_argument('--max-trials', type=int, default=2)
    parser.add_argument('--budget-minutes', type=float, default=90)
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--check-only', action='store_true')
    parser.add_argument('--evaluate-checkpoint', default=None, help=argparse.SUPPRESS)
    parser.add_argument('--metrics-output', default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not 0 <= args.max_trials <= 2:
        parser.error('--max-trials must be 0, 1, or 2.')
    if not math.isfinite(args.budget_minutes) or args.budget_minutes <= 0:
        parser.error('--budget-minutes must be positive and finite.')
    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error('Epochs, batch size and patience must be positive.')
    root = Path(args.project_root).resolve() if args.project_root else Path(__file__).resolve().parents[1]
    if args.evaluate_checkpoint:
        if not args.metrics_output:
            parser.error('Evaluation worker requires a metrics output.')
        evaluate_worker(root, args)
    else:
        controller(root, args)

if __name__ == '__main__':
    main()
