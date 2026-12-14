"""
This is my dataset preparation script! I ran this in the earlier stages of my project back 
when I had the full dataset (thus the definition of the project root path being different 
from the current one)
"""

# import necessary libraries
from collections import Counter  # to count how many hands saved per gesture
from contextlib import ExitStack # manages mult zip files, closes them after
import json
import math
from pathlib import Path
import random                    # shuffles candidate hands before selection (w fixed seed)
import sys                       # reads .zip path supplied in terminal (sys.argv[1])
import zipfile                   # reads images directly w/out extracting everything
import numpy as np
from PIL import Image            # helps convert images to RGB, crops + resizes + saves them

# define paths [LOOK AT FILE DESCRIPTION @ THE TOP!]
PROJECT_ROOT = Path(__file__).resolve().parent
ANNOTATIONS = PROJECT_ROOT / 'data' / 'hagrid' / 'annotations'
OUTPUT = PROJECT_ROOT / 'cnn_subset'

# the path w the zip containing my images
ZIP_DIR = Path(sys.argv[1])

# classes (that is, gestures) definition
CLASSES = {'fist', 'palm', 'stop', 'thumb_index', 'no_gesture'}
LIMITS = {'train': 6000, 'val': 1000, 'test': 1000}
    # For the LIMITS, I set... 
    # ['train': 1000, 'val': 200, 'test': 200] – TRIAL 1, total of 7k images
        # 5k training images, 1k validation, 1k testing 
    # ['train': 6000, 'val': 1000, 'test': 1000] – TRIAL 2, total of 40k images
        # 30k training images, 5k validation, 5k testing
IMAGE_SIZE = 128
rng = random.Random(42)

def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # index image filenames w/out extracting the archives
    with ExitStack() as stack: # builds index of images inside zip files
        images = {}
        # find all zip files inside the provided folder
        for path in sorted(ZIP_DIR.glob('*.zip')):
            print(f'Opening {path.name}...', flush=True)
            try:
                # open each arcgive w/out extracting the whole dataset
                archive = stack.enter_context(zipfile.ZipFile(path))
            except zipfile.BadZipFile:
                raise ValueError(
                    f'Cannot open ZIP archive: {path}. '
                    'Check whether its download finished.')

            for name in archive.namelist():
                if Path(name).suffix.lower() in {'.jpg', '.jpeg', '.png'}:
                    image_id = Path(name).stem
                    if image_id in images:
                        raise ValueError(f'Duplicate image ID: {image_id}')
                    images[image_id] = (archive, name)
                    # this basically builds a table w the following form:
                    # Image ID ––> archive containing it ––> filename inside archive

        if not images:
            raise ValueError(f'No images found in ZIPs inside {ZIP_DIR}')

        print(f'Indexed {len(images):,} images.', flush=True)

        # read annotations separately for each split
        for split, limit in LIMITS.items():
            candidates = []
            # finds gesture annotation files for that script
            annotation_files = sorted((ANNOTATIONS / split).glob('*.json'))
            if not annotation_files:
                raise FileNotFoundError(f'No annotations for {split}')
            for path in annotation_files:
                entries = json.loads(path.read_text())
                for image_id, entry in entries.items():
                    labels = entry.get('labels', []) # gesture label of hand
                    boxes = entry.get('bboxes', [])  # bounding box around each hand
                    hands = entry.get('hand_landmarks', []) # the 21 (x,y) coord
                    user_id = entry.get('user_id')          # identifier of person
                    if not user_id or image_id not in images:
                        continue
                    if not (len(labels) == len(boxes) == len(hands)):
                        continue
                    # keep valid candidate hands
                    for index, label in enumerate(labels):
                        if label not in CLASSES:
                            continue
                        try:
                            points = np.asarray(hands[index], dtype=float)
                            box = np.asarray(boxes[index], dtype=float)
                        except (ValueError, TypeError):
                            continue
                        # check for exactly 21x2 coordinates
                        if points.shape != (21, 2) or box.shape != (4,):
                            continue
                        if not np.isfinite(points).all() or not np.isfinite(box).all():
                            continue
                        if box[2] <= 0 or box[3] <= 0:
                            continue
                        candidates.append(
                            (image_id, index, label, user_id, box, points)
                        )
            # randomize selection
            rng.shuffle(candidates)
            counts = Counter() # number of saved hands per gesture
            records = []       # annotations for saved crops
            seen = set()       # hands already considered 4 saving
            split_dir = OUTPUT / split
            split_dir.mkdir(exist_ok=True)

            for image_id, index, label, user_id, box, points in candidates:
                key = (image_id, index)
                # skip a hand if class has already reached limit!
                if counts[label] >= limit or key in seen:
                    continue
                seen.add(key)
                # load selected image, calculate square crop
                archive, member = images[image_id]
                with archive.open(member) as source:
                    image = Image.open(source).convert('RGB') # convert to rgb
                width, height = image.size
                # convert normalized bounding into pixels
                x, y, bw, bh = box * [width, height, width, height]
                # square crop w 20% extra space (total 120%)
                side = max(1, math.ceil(max(bw, bh) * 1.2))
                # position square around center of bounding box
                left = math.floor(x + bw / 2 - side / 2)
                top = math.floor(y + bh / 2 - side / 2)

                # use Pillow to pad outside-image regions w black
                crop = image.crop((left, top, left + side, top + side))
                crop = crop.resize(
                    (IMAGE_SIZE, IMAGE_SIZE),
                    Image.Resampling.LANCZOS,
                )
                # landmarks relative to the square crop
                targets = (
                    points * [width, height] - [left, top]
                ) / side
                # save image + corresponding annotation
                filename = f'{image_id}_hand{index}.jpg'
                crop.save(split_dir / filename, quality=90)

                records.append({
                    'file': f'{split}/{filename}',
                    'landmarks': targets.tolist(),
                    'label': label,
                    'user_id': user_id,
                    'image_id': image_id,
                    'hand_index': index,
                })
                counts[label] += 1
                if len(records) % 500 == 0:
                    print(f'{split}: saved {len(records)} crops', flush=True)
                if all(counts[label] >= limit for label in CLASSES):
                    break
            # save the annotations in their corresponding .json split
            (OUTPUT / f'{split}.json').write_text(
                json.dumps(records)
            )
            print(f'{split} completed: {dict(counts)}', flush=True)

            if any(counts[label] < limit for label in CLASSES):
                print('Some classes had fewer available valid hands.')


if __name__ == '__main__':
    main()