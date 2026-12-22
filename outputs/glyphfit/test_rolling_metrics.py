from rolling_metrics import RollingCounts
import torch


def test_window():
    r = RollingCounts(2000, 5)
    for i in range(2000):
        r.add(torch.tensor([512, 1, 2, 0, 0]))
    r = RollingCounts(2000, 5, r.state())
    for i in range(100):
        r.add(torch.tensor([500, 0, 0, 8, 4]))
    row = r.display({})
    assert row['errors'] == 1900 and row['char_errors'] == 3800
    assert row['samples'] == 1900*512+100*500
    assert row['exact'] == 1 - 1900/row['samples']
    assert row['mutated'] == 400 and row['exact_replays'] == 800


if __name__ == '__main__':
    test_window()
    print('PASS')
