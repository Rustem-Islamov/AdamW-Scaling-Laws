import numpy as np
import torch


class DataLoader:
    """Splits a flat uint16 token file into non-overlapping sequences and serves them in a random
    order (a fresh permutation per epoch, seeded with seed + epoch). Every call returns this rank's
    `batch_size` sequences and moves the shared position by batch_size * world_size, so one
    optimizer step always uses one contiguous slice of the permutation, whatever the GPU and
    micro-batch split."""

    def __init__(self, filename, batch_size, sequence_length, rank=0, world_size=1, seed=42):
        self.tokens = np.memmap(filename, dtype=np.uint16, mode='r')
        self.B, self.T = batch_size, sequence_length
        self.rank, self.world_size = rank, world_size
        self.seed = seed
        self.num_sequences = len(self.tokens) // sequence_length
        self.epoch = 0
        self.position = 0
        self.order = np.random.default_rng(self.seed).permutation(self.num_sequences)

    def next_batch(self):
        begin = self.position + self.rank * self.B
        if begin + self.B > self.num_sequences:  # epoch exhausted: reshuffle
            self.epoch += 1
            self.position = 0
            self.order = np.random.default_rng(self.seed + self.epoch).permutation(self.num_sequences)
            begin = self.rank * self.B
        offsets = self.order[begin:begin + self.B] * self.T
        self.position += self.B * self.world_size
        x = np.stack([self.tokens[o:o + self.T] for o in offsets]).astype(np.int64)
        y = np.stack([self.tokens[o + 1:o + 1 + self.T] for o in offsets]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)
