# hear-you-scrape

<p align="center"><img src="docs/poster.png" width="360" alt="Parody of the Alien (1979) poster: the egg is the spectrogram of a real scrape"></p>

We try to tell if a surface is **wood, metal, textile or polymer** from the sound or vibration of a scrape, including
on a recording setup the model has never seen.

## Main results

The approach that worked best is a small encoder trained from scratch, with a self-supervised (JEPA) objective,
on recordings of the same texture touched by different people. It learns to recognise the surface rather than the
person, and this carries over to devices it has never seen. Frozen, it finds another recording of the same surface
on 8 other datasets 0.773 of the time, against 0.33 by chance. Averaging several short windows before the training
loss helps clearly: on people and textures never seen in training, it picks the right texture 0.704 of the time
(chance 0.33).

The material family on a new device remains hard. Without any label, the best option is still CLAP compared with
sentences such as "the sound of scraping wood": 0.502 balanced accuracy for four families, against 0.25 by chance.
Fine-tuning CLAP does not clearly improve on it. Labelling two surfaces per family on the new device brings it to
0.64 on a locked test. The JEPA encoder does not group surfaces by family, even within one device.

Details and confidence intervals are in the notebooks and the full report. All results except the known-setup one
(new surfaces of a setup seen in training, about 0.74) were tested against thresholds written down before the run.

![Devillard, new people and new textures](docs/new_people_new_textures.png)

<p align="center"><img src="docs/identity_vs_family.png" width="480" alt="Gain over a random CNN: surface identity vs family, same vs different device"></p>

## What does not work

- **Family on a new setup.** No trained model is clearly above CLAP with text (0.50). The frozen Devillard JEPA encoder with a probe reaches 0.380, against 0.383 for a random CNN.
- **Variation between datasets.** Cluster, SENS3 and TUM stay below 0.40 with every method in the figure below. The phones change the most from one method to the next.
- **Matching across devices.** Finding the same material recorded by another device (LMT69 vs LMT108) stays near chance.

![Family on a dataset never seen, per dataset](docs/family_unseen_dataset.png)

## Where things are

| | |
|---|---|
| [`jepa/`](jepa/README.md) | the three JEPA notebooks with their minimal code and result tables |
| [full JEPA report](https://github.com/leopoldch/hear-you-scrape/blob/physical-lejepa/physical_jepa/BILAN.md) (branch `physical-lejepa`) | every pre-registered test, the failures, the limits |
| branch `lodo` | the benchmark where each dataset is left out in turn |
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
