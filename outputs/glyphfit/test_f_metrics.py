"""F/F2 checkpoint selection and console window regression tests."""
import torch
from train_f import should_save_best
from rolling_metrics import RollingCounts


def test_best():
    best = dict(exact=.99, hard_exact=.98)
    for normal, hard, expected in [
        (.98, 1., False), (1., .90, True), (.99, .97, False),
        (.99, .99, True), (.99, .98, True),
    ]:
        row = dict(exact=normal, hard_exact=hard)
        assert should_save_best(row, best, 2000, 2000) == expected
        assert not should_save_best(row, best, 123, 2000)
        assert should_save_best(row, None, 123, 2000)


def test_windows():
    sma, recent = RollingCounts(2000, 2), RollingCounts(100, 2)
    for i in range(2050):
        errors = torch.tensor([1, 0] if i < 2000 else [0, 2])
        sma.add(errors)
        recent.add(errors)
        if i == 1999:
            sma = RollingCounts(2000, 2, sma.state())
            recent = RollingCounts(100, 2, recent.state())
    assert sma.totals() == [1950, 100]
    assert recent.totals() == [50, 100]


if __name__ == '__main__':
    test_best()
    test_windows()
    print('PASS')
