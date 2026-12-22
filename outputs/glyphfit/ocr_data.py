"""On-demand PyTorch samples. No model weights or image files required."""
import argparse
import random
import time

import torch
from torch.utils.data import Dataset, DataLoader

if __package__:
    from .generate import generate
else:
    from generate import generate

TOTAL = 26**4
VALID = TOTAL // 10


def word_at(index):
    return ''.join(chr(97 + (index // 26**i) % 26) for i in (3, 2, 1, 0))


class OCRDataset(Dataset):
    """A finite epoch of uint8 CHW images and four int64 class indices.

    The fixed word partition is independent of the augmentation seed.
    Set epoch before iterating. Even persistent DataLoader workers see changes.
    """
    def __init__(self, size=100_000, split='train', seed=42):
        if size < 1 or split not in ('train', 'val'):
            raise ValueError('Use a positive size and train or val')
        self.size, self.split, self.seed = size, split, seed
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    def __len__(self):
        return self.size

    def set_epoch(self, epoch):
        if epoch < 0:
            raise ValueError('epoch must be nonnegative')
        self._epoch.fill_(epoch)

    def __getitem__(self, index):
        if not 0 <= index < self.size:
            raise IndexError(index)
        epoch = self._epoch.item() if self.split == 'train' else 0
        rng = random.Random(f'{self.seed}/{self.split}/{epoch}/{index}')
        slot = rng.randrange(VALID) if self.split == 'val' else rng.randrange(VALID, TOTAL)
        # A bijection mod 26**4 scatters the two disjoint ranges across a-z.
        word = word_at((slot * 104729 + 7919) % TOTAL)
        image, _ = generate(word, rng)
        pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        return pixels.view(100, 120, 3).permute(2, 0, 1), torch.tensor(
            [ord(c)-97 for c in word], dtype=torch.long)


def main():
    parser = argparse.ArgumentParser(description='Test online OCR data throughput')
    parser.add_argument('--size', type=int, default=10000)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--split', choices=['train', 'val'], default='train')
    args = parser.parse_args()
    ds = OCRDataset(args.size, args.split, args.seed)
    loader = DataLoader(ds, batch_size=args.batch, num_workers=args.workers)
    start = time.perf_counter()
    count = 0
    for images, labels in loader:
        if not count:
            print(images.shape, images.dtype, labels.shape, labels.dtype,
                  ''.join(chr(97+c) for c in labels[0].tolist()))
        count += len(images)
    duration = time.perf_counter()-start
    print(f'{count} samples in {duration:.2f}s, {count/duration:.0f} images/s')


if __name__ == '__main__':
    main()
