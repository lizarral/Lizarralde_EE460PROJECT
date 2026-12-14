"""
Code that I ran when I imported the two dataset subsets in order to check that all splits 
were made up of different people
"""
# import libraries
import json
from pathlib import Path
from itertools import combinations

# define path
data_dir = Path('data/hagrid_subset/subset_40k')

# load annotation records
records = {
    split: json.loads((data_dir / f'{split}.json').read_text())
    for split in ('train', 'val', 'test')
}

# check that no user or image id coincide
for field in ('user_id', 'image_id'):
    print(f'\nChecking {field}:')

    groups = {}
    for split, rows in records.items():
        missing = sum(not row.get(field) for row in rows)
        print(f'  {split}: {missing} missing IDs')
        groups[split] = {
            row[field] for row in rows if row.get(field)
        }

    for first, second in combinations(groups, 2):
        overlap = groups[first] & groups[second]
        print(f'  {first} vs {second}: {len(overlap)} overlapping IDs')
