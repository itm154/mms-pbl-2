import ast
from pathlib import Path

import numpy as np
import pandas as pd


def parse_cascade(tree_file: Path, bin_minutes: float = 10.0) -> pd.DataFrame:
    nodes = {}  # tid -> earliest delay_min

    with open(tree_file, "r") as f:
        for line in f:
            line = line.strip()
            if "->" not in line:
                continue
            left, right = line.split("->", 1)
            for part in (left, right):
                if part == "ROOT":
                    continue
                uid, tid, delay = ast.literal_eval(part)
                delay = float(delay)
                if tid not in nodes or delay < nodes[tid]:
                    nodes[tid] = delay

    delays = np.array(list(nodes.values()), dtype=float)
    delays = delays[delays >= 0]  # drop any negative clock-skew artifacts

    bins = (delays / bin_minutes).astype(int)
    n_bins = int(bins.max()) + 1

    counts = np.bincount(bins, minlength=n_bins)
    return pd.DataFrame(
        {
            "time_step": np.arange(n_bins),
            "active_spreaders": counts,
        }
    )


def read_label(label_file: Path) -> list:
    id = []

    with open(label_file, "r") as f:
        for line in f:
            line = line.strip()
            if "false:" not in line:
                continue
            _, tid = line.split(":", 1)
            id.append(tid)

    return id


def main():
    for dirnum in range(15, 17):
        label_path = Path(f"data/twitter{dirnum}/label.txt")

        tids = read_label(label_path)

        results = []
        for tid in tids:
            cascade_path = Path(f"data/twitter16/tree/{tid}.txt")
            if not cascade_path.exists():
                continue
            df = parse_cascade(cascade_path, bin_minutes=5.0)
            s = df["active_spreaders"]

            total_nodes = int(s.sum())
            peak_bin = int(s.idxmax())
            peak_val = int(s.max())
            bin0_val = int(s.iloc[0])

            # Early peak (between 10 min and 3 hours for 5-min bins)
            if not (2 <= peak_bin <= 36):
                continue
            # Must actually grow from t=0 to peak
            if peak_val <= bin0_val:
                continue
            # Pre-peak density: avoid mostly-zero curves
            pre_peak_nonzero = (s.iloc[: peak_bin + 1] > 0).mean()
            if pre_peak_nonzero < 0.7:
                continue

            growth_rate = (peak_val - bin0_val) / peak_bin
            results.append(
                (tid, total_nodes, peak_bin, bin0_val, peak_val, growth_rate)
            )

        results.sort(key=lambda x: x[1], reverse=True)  # sort by total_nodes
        for r in results[:15]:
            print(
                f"id={r[0]}  nodes={r[1]}  peak_bin={r[2]}  bin0={r[3]}  peak={r[4]}  rate={r[5]:.2f}"
            )

    id = "633961125126668288"
    try:
        df = parse_cascade(Path(f"data/twitter15/tree/{id}.txt"))
    except FileNotFoundError:
        df = parse_cascade(Path(f"data/twitter16/tree/{id}.txt"))

    df.to_csv("data/twitter.csv", index=False)


if __name__ == "__main__":
    main()
