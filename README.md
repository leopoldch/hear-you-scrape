# hear-you-scrape

<p align="center"><img src="docs/poster.png" width="360" alt="Parody of the Alien (1979) poster: the egg is the spectrogram of a real scrape"></p>

We try to tell if a surface is **wood, metal, textile or polymer** from the sound or vibration of a scrape, including
on a recording setup the model has never seen.

## Main results

| Task | Method | Score | Chance |
|---|---|---|---|
| Family on a dataset never seen, no label (10 datasets, leave one out) | CLAP compared with sentences ("the sound of scraping wood") | 0.502 | 0.25 |
| same | best fine-tuned CLAP (text descriptions + contrastive + distillation) | 0.528, gain +0.026 [-0.006, 0.057], not significant | 0.25 |
| Texture of new people (Devillard, 10 textures) | JEPA from scratch, pairs = same texture, other person | 0.689, **+0.067 [0.027, 0.107]** over pairs from the same trial (supervised: 0.711) | 0.10 |
| New people AND new textures (Devillard, 3 candidates) | same, each view = mean of 8 windows before the loss | 0.704, **+0.081 [0.051, 0.112]** over single windows at the same budget | 0.33 |
| Same surface, another recording, 8 other datasets (frozen encoder) | the Devillard JEPA encoder | 0.773, **+0.114 [0.092, 0.138]** over a random CNN | 0.33 |
| Another surface of the same family, same datasets (frozen) | same | +0.009 [-0.004, 0.022] over a random CNN | 0.33 |

Scores are balanced accuracy or top-1 on surfaces, people or datasets never used for training. Intervals are 95 %
paired bootstraps. Each threshold was written down before the run.

![Devillard, new people and new textures](docs/jepa_j12.png)

The JEPA encoder learns the **identity of a surface**, and this carries over to other devices, inside each device.
It does not learn the **material family**, even inside one device:

<p align="center"><img src="docs/jepa_2x2.png" width="480" alt="Gain over a random CNN: surface identity vs family, same vs different device"></p>

## What does not work

- **Family on a new setup.** No trained model is clearly above CLAP with text (0.50). The frozen Devillard JEPA encoder with a probe reaches 0.380, against 0.383 for a random CNN.
- **Variation between datasets.** Cluster, SENS3 and TUM stay below 0.40 with every method in the figure below. The phones change the most from one method to the next.
- **Matching across devices.** Finding the same material recorded by another device (LMT69 vs LMT108) stays near chance.

![Family on a dataset never seen, per dataset](docs/lodo_per_target.png)

Earlier results on `main` ([RESULTS.md](RESULTS.md)):
- **Known setup:** new surfaces of a setup already seen in training reach about 0.74.
- **A few labels:** two labeled surfaces per family on the new setup give 0.64 on a locked test.

## Where things are

| | |
|---|---|
| [`jepa/`](jepa/README.md) | the three JEPA notebooks with their minimal code and result tables |
| [BILAN.md](https://github.com/leopoldch/hear-you-scrape/blob/physical-lejepa/physical_jepa/BILAN.md) (branch `physical-lejepa`) | the full JEPA report: every pre-registered test, the failures, the limits |
| branch `lodo` | the leave-one-dataset-out benchmark (`results/lodo/`) |
| [RESULTS.md](RESULTS.md) | one line per earlier experiment |
| `data.ipynb`, `signals.ipynb`, `known_setup.ipynb`, `new_setup.ipynb`, `few_labels.ipynb`, `fine_tuning.ipynb`, `synthetic.ipynb`, `friction.ipynb`, `velocity_consistency.ipynb` | earlier notebooks (data download, signals, known and new setups, few labels, fine-tuning, friction) |

The figures above come from `jepa/results/` with `python jepa/make_figures.py`.

The fine-tuned CLAP models are on Hugging Face:
[lchappuis/hear-you-scrape-clap](https://huggingface.co/lchappuis/hear-you-scrape-clap). They are for research only:
they do worse than the original CLAP on a setup they have not seen.

## Data

The data is not in the repo. `data.ipynb` downloads it from the authors:
[Cluster](https://doi.org/10.6084/m9.figshare.29438288),
[LMT108 and LMT69](https://zeus.lkn.ei.tum.de/downloads/texture/),
[HaTT](https://repository.upenn.edu/handle/20.500.14332/30085),
[TUM building materials](https://mediatum.ub.tum.de/1474014),
[SENS3](https://www.sens3.net/surfaces),
[Devillard 2025](https://doi.org/10.6084/m9.figshare.26965267),
[Greatest Hits](https://andrewowens.com/vis/hits.html).

## Run

```
uv sync
uv run jupyter lab
```
