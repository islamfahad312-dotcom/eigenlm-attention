"""Draw results/training_curve.png from the logged losses."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

here = Path(__file__).parent
d = pd.read_csv(here / "training_log.csv")
v = d.dropna()
fig, ax = plt.subplots(figsize=(7.5, 3.8), constrained_layout=True)
ax.plot(d.batch, d.train_loss, color="#2a6fb0", lw=1.6, label="training loss (mean of 100 batches)")
ax.plot(v.batch, v.val_loss, "o", color="#c8553d", label="validation loss")
for b, y in zip(v.batch, v.val_loss):
    ax.annotate(f"{y:.2f}", (b, y), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=9)
ax.set(xlabel="batch", ylabel="cross-entropy loss", ylim=(4, 10.6), title="EigenLM v15 pilot run, 14.0M parameters")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)
fig.savefig(here / "training_curve.png", dpi=160)
