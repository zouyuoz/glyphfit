"""Compact training output and a stdin filter for older replay logs."""
import json
import shutil
import sys


class ReplayTable:
    def __init__(self):
        self.lines = 0
        self.columns = None

    def show(self, arm, row):
        width = shutil.get_terminal_size(fallback=(120, 24)).columns
        replay = row["mutated"] + row["exact_replays"]
        rate = replay / (row["samples"] + replay)
        fields = [
            ("Step", 7, str(row["step"])),
            ("Exact", 9, f'{row["exact"]:.4%}'),
            ("Errors", 7, str(row["errors"])),
            ("Loss", 10, f'{row["loss"]:.4e}'),
            ("Pool", 5, str(row["pool"]) if row["collecting"] else "off"),
            ("Replay", 7, f'{rate:.2%}'),
            ("Char", 9, f'{row["char_accuracy"]:.4%}'),
            ("LR", 8, f'{row["lr"]:.2e}'),
            ("CE", 10, f'{row["ce"]:.4e}'),
            ("KD", 10, "-" if row["kd"] is None else f'{row["kd"]:.4e}'),
            ("Target", 6, f'{row["target_rate"]:.0%}'),
            ("Samples", 8, str(row["samples"])),
        ]
        header, line = '#', arm
        for label, size, value in fields:
            size = max(size, len(value))
            if len(line) + size + 1 >= width:
                break
            header += f' {label:>{size}}'
            line += f' {value:>{size}}'
        if self.lines % 18 == 0 or header != self.columns:
            print(header, flush=True)
            self.columns = header
        print(line, flush=True)
        self.lines += 1


if __name__ == "__main__":
    import signal
    signal.signal(signal.SIGPIPE, signal.SIG_DFL)
    table = ReplayTable()
    try:
        for raw in sys.stdin:
            arm, _, data = raw.partition(" ")
            if arm in ("B", "C", "D") and data.startswith("{"):
                try:
                    table.show(arm, json.loads(data))
                    continue
                except (KeyError, ValueError):
                    pass
            print(raw, end="", flush=True)
    except KeyboardInterrupt:
        pass
