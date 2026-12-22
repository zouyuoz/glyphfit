"""Small deterministic checks for mining and replay bookkeeping."""
from types import SimpleNamespace
from collections import Counter
import torch
from train_replay import Buffer, Samples, fraction


def test_mining():
    settings = SimpleNamespace(seed=42, capacity=100, max_uses=30, margin=.5,
                               replay_rate=.25, batch=16)
    data = Samples('train', 16, 42, True)
    y = torch.zeros((16, 4), dtype=torch.long)
    scores = torch.zeros((16, 4, 26))
    scores[:, :, 0] = 10
    scores[0, 2, 1] = 9.9  # correct, low confidence
    scores[1, 2, 1] = 14   # wrong
    for arm in 'BCD':
        b = Buffer(arm, settings)
        b.rate = fraction(0.0)
        stats = Counter()
        b.observe(0, scores, y, [], [], stats)
        assert stats['errors'] == stats['char_errors'] == 1
        assert not b.collecting and not b.items
        # 84 previous correct predictions + 15/16 now = exactly 99%.
        stats = Counter(samples=84)
        b.observe(0, scores, y, [], [], stats)
        assert b.collecting and stats['samples'] == 100
        assert [item[0] for item in b.items] == ([0, 1] if arm == 'D' else [1])
        assert b.draw(data) == ([], [], None)
        b.rate = settings.replay_rate
        slots, mutations, batch = b.draw(data)
        for i, slot in enumerate(slots):
            ref = data[b.items[slot][0]]
            assert torch.equal(batch[1][i], ref[1])
            assert torch.equal(batch[0][i], ref[0]) != mutations[i]
        if arm == 'D':
            stats.clear()
            b.observe(0, scores, y, slots, mutations, stats)
            assert stats['samples'] == 14 and stats['near_replays'] == 1
        if arm == 'B':
            scores2 = scores.clone()
            scores2[1, 2, 1] = 0
            for _ in range(5):
                b.observe(0, scores2, y, slots, mutations, Counter())
            assert not b.items
    assert [fraction(x) for x in (.98,.99,.999,.9999)] == [0,.05,.15,.25]


if __name__ == '__main__':
    test_mining()
    print('PASS mining, mutation, labels, retirement and online counts')
