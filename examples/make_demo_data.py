from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / "data"
fields = root / "fields"
fields.mkdir(parents=True, exist_ok=True)

x = np.linspace(0, 1, 32)
y = np.linspace(0, 1, 32)
t = np.linspace(0, 1, 25)
xx, yy = np.meshgrid(x, y)
rows = []
for i, (Re, alpha, beta, split) in enumerate([
    (800, 0.0, 1.0, "train"),
    (1000, 0.2, 1.1, "train"),
    (1200, 0.4, 1.2, "train"),
    (1400, 0.6, 1.3, "val"),
    (1600, 0.8, 1.4, "test"),
]):
    sid = f"case_{i+1:03d}"
    omega = 2 * np.pi * (1.0 + 0.2 * alpha)
    decay = 0.2 + 0.0001 * Re
    frames = []
    for ti in t:
        # Low-rank-ish time-varying field with transient term.
        f = (
            np.sin(np.pi * xx) * np.sin(np.pi * yy) * np.cos(omega * ti)
            + 0.3 * beta * np.cos(2 * np.pi * xx) * np.sin(np.pi * yy) * np.sin(omega * ti)
            + 0.25 * np.exp(-decay * ti) * np.exp(-((xx - 0.25 - 0.2 * ti) ** 2 + (yy - 0.55) ** 2) / 0.02)
        )
        frames.append(pd.DataFrame({"x": xx.ravel(), "y": yy.ravel(), "t": ti, "f": f.ravel()}))
    pd.concat(frames, ignore_index=True).to_csv(fields / f"{sid}.csv", index=False)
    rows.append({"sample_id": sid, "field_csv": f"fields/{sid}.csv", "split": split, "Re": Re, "alpha": alpha, "beta": beta})

pd.DataFrame(rows).to_csv(root / "conditions.csv", index=False)
pd.DataFrame([{"Re": 1300, "alpha": 0.5, "beta": 1.25}]).to_csv(root / "query_condition.csv", index=False)
print(root / "conditions.csv")
