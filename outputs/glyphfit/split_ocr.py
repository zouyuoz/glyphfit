"""Fixed word partitions used for model comparisons and calibration."""

from functools import lru_cache

from generate import ROOT


@lru_cache(None)
def vocabulary(group):
    # Preserve the published split even in a checkout without the source PNGs.
    excluded = set((ROOT / "excluded_words.txt").read_text().splitlines())
    if (ROOT / "targets").is_dir():
        excluded.update(p.name for p in (ROOT / "targets").iterdir() if p.is_dir())
    lo, hi = {"train": (91400, 26**4), "val": (45700, 91400), "test": (0, 45700)}[group]
    words = []
    for slot in range(lo, hi):
        index = (slot * 104729 + 7919) % 26**4
        word = "".join(chr(97 + (index // 26**i) % 26) for i in (3, 2, 1, 0))
        if word not in excluded:
            words.append(word)
    return words
