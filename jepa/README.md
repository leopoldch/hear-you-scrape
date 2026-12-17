# JEPA from scratch: what worked

Three notebooks, one per positive result of the JEPA campaign. A small CNN is trained **from scratch** (no CLAP or
other pretrained model as input) with LeJEPA: two views are pulled to their centre, and SIGReg keeps the
representation spread out.

| Notebook | Question | Result (95 % interval) |
|---|---|---|
| [`01_same_texture_other_person.ipynb`](01_same_texture_other_person.ipynb) | Pairs = same texture rubbed by two people (Devillard). Texture of new people? | 0.689 vs 0.622 for the same trial, **+0.067 [0.027, 0.107]**; supervised 0.711 |
| [`02_mean_of_8_windows.ipynb`](02_mean_of_8_windows.ipynb) | Views = mean of 8 windows (4 s) before the loss. New people AND new textures? | **0.704** vs 0.623 at the same budget, **+0.081 [0.051, 0.112]** |
| [`03_frozen_retrieval_other_devices.ipynb`](03_frozen_retrieval_other_devices.ipynb) | Frozen, on 8 other datasets: same surface? same family? | surface **+0.114 [0.092, 0.138]** over a random CNN; family +0.009 [-0.004, 0.022] |

**Files.**
- `core.py`: the minimal code. It has the CNN, SIGReg and the LeJEPA loss, Devillard loading, the two pair samplers, the training loop, the evaluations and the bootstraps.
- `results/`: compact tables exported from the experiment runs.
- `make_figures.py`: makes the figures in `../docs/` from `results/`.

**Rerun.**
- The notebooks read `results/` and run anywhere with numpy, pandas, torch, torchaudio and matplotlib.
- With the Devillard windows (`DEVILLARD_NPZ=/path/to/windows.npz`) and a GPU, each notebook also trains 20 steps to check the code. This check is not a result.
- `RETRAIN = True` reruns the full protocol (about 1 h per notebook).
- Notebook 3 starts from encoders trained on Devillard and from the benchmark windows. Its full pipeline is on the `physical-lejepa` branch.

**Full report.** It covers every pre-registered test, the failures and the limits:
[BILAN.md on the `physical-lejepa` branch](https://github.com/leopoldch/hear-you-scrape/blob/physical-lejepa/physical_jepa/BILAN.md).
The plan with all thresholds written before the runs is in `physical_jepa/plan.md` on the same branch.
