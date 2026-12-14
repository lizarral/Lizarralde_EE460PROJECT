"""
Code I used to train the landmark CNN! More details in the comments
"""
# import libraries –all of these previously explained in other files :D
import argparse
import json
from pathlib import Path
import random
import time
import numpy as np
from PIL import Image, ImageEnhance
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from cnn_model import LandmarkCNN # my CNN definition!

# define paths and image size
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_SIZE = 128

# class that loads one hand example + its coordinate targets
class LandmarkDataset(Dataset):
    # define how PyTorch accesses my dataset
    def __init__(self, root, split, brightness=0.0, contrast=0.0):
        self.root = root
        # augmentation settings
        self.brightness = brightness
        self.contrast = contrast
        self.records = json.loads(
            (root / f'{split}.json').read_text() # loads annotations only!
        )

    # return # of hand examples
    def __len__(self):
        return len(self.records)
    
    # when PyTorch requests one example...
    def __getitem__(self, index):
        # (1) find hand's annotation record
        record = self.records[index]
        # (2) open cropped image
        with Image.open(self.root / record['file']) as source:
            # (3) convert to rgb
            image = source.convert('RGB')
            # (4) option to change brightness + contrast
            if self.brightness > 0:
                factor = random.uniform(
                    1 - self.brightness, 1 + self.brightness
                )
                image = ImageEnhance.Brightness(image).enhance(factor)

            if self.contrast > 0:
                factor = random.uniform(
                    1 - self.contrast, 1 + self.contrast
                )
                image = ImageEnhance.Contrast(image).enhance(factor)
            pixels = np.asarray(image, dtype=np.float32) / 255.0 # again we normalize pixels
        # (5) convert into tensor
        image_tensor = torch.from_numpy(
            pixels.transpose(2, 0, 1).copy() # we need to go from (H,W,RGB) to (RGB,H,W)
        )
        points = np.asarray(
            record['landmarks'], dtype=np.float32
        )
        # (6) returns one training pair
        targets = torch.from_numpy(points.reshape(42))
        return image_tensor, targets

# make sure to reject shared people or source images across splits
def check_overlap(train_dataset, val_dataset):
    for field in ('user_id', 'image_id'):
        # check identities
        train_ids = {r[field] for r in train_dataset.records}
        val_ids = {r[field] for r in val_dataset.records}
        # if an id present in both sets training is stopped
        if train_ids & val_ids:
            raise ValueError(
                f'Train/validation overlap in {field}'
            )

# make a pass thru a whole split
def run_epoch(model, loader, criterion, device, optimizer=None):
    # if an optimizer supplied = train, else = validate
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_distance = 0.0
    total_samples = 0

    # receives a batch at a time
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)

        if training:
            optimizer.zero_grad(set_to_none=True) # clear gradients from prev batch

        with torch.set_grad_enabled(training):
            # predict coordinates, measure differences from annotated coordinate
            predictions = model(images)
            loss = criterion(predictions, targets)

            if not torch.isfinite(loss).item():
                raise RuntimeError('Non-finite loss encountered.')

            if training:
                loss.backward()
                optimizer.step()

        # mean Euclidean landmark distance in crop pixels
        differences = (
            predictions.detach().reshape(-1, 21, 2)
            - targets.reshape(-1, 21, 2)
        )
        distances = torch.linalg.vector_norm(
            differences, dim=2
        ).mean(dim=1)

        count = images.size(0)
        total_loss += loss.item() * count
        total_distance += distances.sum().item() * IMAGE_SIZE
        total_samples += count

    return (
        total_loss / total_samples,
        total_distance / total_samples,
    )

# organize one complete experiment
def train_trial(config):
    # this trains one configuration + returns a summary for an agent!
    random.seed(config['seed'])
    np.random.seed(config['seed'])
    torch.manual_seed(config['seed'])

    # define paths
    data_dir = PROJECT_ROOT / config['data']
    output_dir = PROJECT_ROOT / config['output']

    # use different folder for each experiment
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / 'cnn_best.pt').exists():
        raise FileExistsError(
            f'{output_dir} already contains a model. '
            'Choose a new --output folder.'
        )

    device = torch.device('mps') # using my mac's cpu for this

    # augmentation only received during training
    train_dataset = LandmarkDataset(
        data_dir,
        'train',
        brightness=config['brightness'],
        contrast=config['contrast'],
    )

    # no augmentation for validation
    val_dataset = LandmarkDataset(data_dir, 'val')
    check_overlap(train_dataset, val_dataset)

    print(
        f'Training: {len(train_dataset)} hands; '
        f'validation: {len(val_dataset)} hands',
        flush=True,
    )

    generator = torch.Generator().manual_seed(config['seed'])

    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=0,
    )
    # create model + loss + optimizer
    model = LandmarkCNN().to(device)
    criterion = nn.SmoothL1Loss() # measure coordinate prediction errors
    optimizer = torch.optim.Adam( # update trainable weights using gradients
        model.parameters(),
        lr=config['learning_rate'],
    )

    (output_dir / 'config.json').write_text(
        json.dumps(config, indent=2)
    )

    best_val_loss = float('inf')
    best_val_error = None
    best_epoch = None
    stale_epochs = 0
    history = []
    trial_start = time.perf_counter()

    # repeat training and validation for each epoch
    for epoch in range(1, config['epochs'] + 1):
        epoch_start = time.perf_counter()

        train_loss, train_error = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_error = run_epoch(
            model, val_loader, criterion, device
        )

        seconds = time.perf_counter() - epoch_start

        print(
            f"Epoch {epoch}/{config['epochs']} | "
            f'train loss={train_loss:.5f} | '
            f'val loss={val_loss:.5f} | '
            f'val error={val_error:.2f}px | '
            f'time={seconds:.1f}s',
            flush=True,
        )

        history.append({
            'epoch': epoch,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'train_error_px': train_error,
            'val_error_px': val_error,
            'seconds': seconds,
        })

        # choose the checkpoint with the lowest validation loss.
        improved = val_loss < best_val_loss

        if improved:
            best_val_loss = val_loss
            best_val_error = val_error
            best_epoch = epoch
            stale_epochs = 0  # counter is reset
        else:
            stale_epochs += 1 # we keep counting :(

        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_loss': val_loss,
            'val_error_px': val_error,
            'image_size': IMAGE_SIZE,
            'config': config,
        }

        torch.save(checkpoint, output_dir / 'cnn_last.pt')

        if improved:
            torch.save(checkpoint, output_dir / 'cnn_best.pt')

        (output_dir / 'cnn_history.json').write_text( # metrics + timing for completed epochs
            json.dumps(history, indent=2)
        )

        # if counter reaches patience we stop here
        if stale_epochs >= config['patience']:
            print('Early stopping.', flush=True)
            break

    summary = {
        'best_epoch': best_epoch,
        'best_val_loss': best_val_loss,
        'val_error_px_at_best_loss': best_val_error,
        'runtime_seconds': time.perf_counter() - trial_start,
        'checkpoint': str(
            (output_dir / 'cnn_best.pt').relative_to(PROJECT_ROOT)
        ),
        'config': config,
    }

    # metrics + runtime + checkpount path for best epoch
    (output_dir / 'summary.json').write_text(
        json.dumps(summary, indent=2)
    )

    print(
        f'\nBest checkpoint: epoch {best_epoch}, '
        f'validation error={best_val_error:.2f}px'
    )
    print(f'Saved to {output_dir}')
    return summary

# read settings from terminal and start training
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/hagrid_subset/subset_40k')
    parser.add_argument('--output', default='models/cnn_batchnorm')
    parser.add_argument('--epochs', type=int, default=20)
    parser.add_argument('--batch-size', type=int, default=16) # I use a batch size of 16
    parser.add_argument('--learning-rate', type=float, default=0.001)
    parser.add_argument('--brightness', type=float, default=0.2)
    parser.add_argument('--contrast', type=float, default=0.2)
    parser.add_argument('--patience', type=int, default=5)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.patience) < 1:
        parser.error('Epochs, batch size, and patience must be positive.')

    if not 0 < args.learning_rate < float('inf'):
        parser.error('Learning rate must be positive and finite.')

    if not (
        0 <= args.brightness <= 0.5
        and 0 <= args.contrast <= 0.5
    ):
        parser.error('Brightness and contrast must be between 0 and 0.5.')

    train_trial(vars(args))

if __name__ == '__main__':
    main()