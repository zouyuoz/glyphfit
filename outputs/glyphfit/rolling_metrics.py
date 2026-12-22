"""Display-only sliding counts, independent of checkpoint selection windows."""
import torch


class RollingCounts:
    def __init__(self, steps, columns, saved=None, device='cpu'):
        self.rows = torch.zeros((steps, columns), dtype=torch.long, device=device)
        self.seen = 0
        if saved is not None:
            self.rows.copy_(saved['rows'])
            self.seen = saved['seen']

    def add(self, values):
        self.rows[self.seen % len(self.rows)] = values
        self.seen += 1

    def totals(self):
        return self.rows.sum(0).tolist()

    def state(self):
        return dict(rows=self.rows, seen=self.seen)

    def display(self, row):
        n, errors, chars, exact_replays, mutated = self.totals()
        return dict(row, samples=n, errors=errors, char_errors=chars,
                    exact=1-errors/n, char_accuracy=1-chars/(4*n),
                    exact_replays=exact_replays, mutated=mutated)
