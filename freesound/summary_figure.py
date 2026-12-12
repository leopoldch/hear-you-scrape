"""One figure for the README: every model of freesound/plan.md part 2 on our phone recordings.

Run from the repository root after shared_beats, shared_clap and clap_descriptions: python freesound/summary_figure.py
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

beats = pd.read_csv("results/shared_beats_phones.csv", index_col=0)
clap = pd.read_csv("results/shared_clap_phones.csv", index_col=0)
words = pd.read_csv("results/clap_descriptions_phones.csv", index_col=0)
rows = [  # name, score, low, high, trained with Freesound
    ("CLAP fine-tuned on the 6 public datasets", *clap.loc["CLAP fine-tuned on the 6 public datasets", ["score", "low (seed 0)", "high (seed 0)"]], False),
    ("frozen BEATs + logistic", *beats.loc["frozen BEATs + logistic", ["score (mean of seeds)", "low", "high"]], False),
    ("A. BEATs fine-tuned, shared", *beats.loc["BEATs fine-tuned, shared", ["score (mean of seeds)", "low", "high"]], True),
    ("C. CLAP fine-tuned, + Freesound", *clap.loc["CLAP fine-tuned on every source + Freesound", ["score", "low (seed 0)", "high (seed 0)"]], True),
    ("CLAP + text, no training", *clap.loc["CLAP + text (no training)", ["score", "low (seed 0)", "high (seed 0)"]], False),
    ("D. CLAP trained with the Freesound words", *words.loc["CLAP trained with the Freesound words", ["score", "low (seed 0)", "high (seed 0)"]], True),
]
table = pd.DataFrame(rows, columns=["model", "score", "low", "high", "freesound"])
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(table.model, table.score, xerr=[table.score - table.low, table.high - table.score], capsize=3,
        color=["tab:blue" if f else "tab:gray" for f in table.freesound])
ax.axvline(0.25, color="black", linestyle="--", linewidth=1)
ax.text(0.255, -0.6, "chance", fontsize=8)
for y, s in enumerate(table.score):
    ax.text(0.02, y, f"{s:.2f}", va="center", color="white", fontsize=9)
ax.set_xlim(0, 0.8)
ax.set_xlabel("balanced accuracy on our 79 phone recordings\n(blue: trained with Freesound; bars: 95 % interval)")
fig.tight_layout()
fig.savefig("results/big_models_phones.png", dpi=150)
print(table.round(2).to_string(index=False))
