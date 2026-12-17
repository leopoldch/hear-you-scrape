# hear-you-scrape

<p align="center"><img src="docs/poster.png" width="360" alt="Parody of the Alien (1979) poster: the egg is the spectrogram of a real scrape"></p>

*Contact: In Space No One Can Hear You Scrape.*

A surface can look like wood and be plastic. Sliding something on it gives another clue: its sound and its
vibration. We try to say if a surface is **wood, metal, textile or polymer** from a scrape.

The hard part is a **recording setup the model has never seen**: another tool, another sensor, another lab.
We use public datasets (steel tips held by hand, a bare finger, a machine, a drumstick in videos, sounds from
Freesound) and a few recordings made with our phones. Scores are balanced accuracy on surfaces never used for
training. Chance is 0.25 unless said otherwise.

## 1. The datasets differ more than the families

Before any model we looked at the signals. With our two first datasets together (Cluster and LMT108), a PCA or a
clustering finds the **dataset**, not the family. Inside one dataset the families do show up: clearly in LMT108,
where wood has a bump at 150-400 Hz, and partly in Cluster. Sound and vibration are almost unrelated: they are two
different views of the scrape.

![PCA of the spectra, colored by family, by dataset and by speed](results/signals_pca.png)

## 2. A setup the model knows: it works

On new surfaces of a setup seen in training, a small CNN or an SVM on sound and vibration reaches about 0.74, and
frozen BEATs with a logistic regression does the same. This is also where we tested the idea of our proposal:
fine-tuning BEATs with a penalty when two speeds of the same surface get different answers. The penalty changes
nothing (0.75 with or without it). A speed never seen costs only about 0.07, far less than a new setup, so the rest
of the project studies the change of setup.

## 3. A new setup with no label: only text helps a little

Trained on one setup and tested on another, every model we tried stays near chance: domain adaptation, fake or
simulated devices, pretrained encoders, an audio language model.

What works best needs no training. CLAP compares the sound with sentences like "the sound of scraping wood". On a
benchmark of 10 datasets, each left out in turn, it gives 0.50 for four families. It is good on some setups (0.81 on
our phone) and at chance on others (Cluster). On a test locked in advance, 184 building materials recorded with a
tool we had never looked at, it gives 0.38 for a pass mark of 0.50.

What transfers depends on the **kind of contact**. Materials with the same name find each other between two
steel-tip datasets (0.94, chance 0.5), but not between a steel tip and the machine.

![Material family on a dataset never seen, per dataset](docs/family_unseen_dataset.png)

## 4. Training on other setups makes it worse

Fine-tuning CLAP on the other datasets helps on the setups it has seen and hurts on the one it has not: from 0.43 to
0.31, from the first training steps. Mixing weights, augmentations, synthetic scrapes or a lower learning rate do not
fix it. The best variant we found, with text descriptions of the materials, keeps 0.53 on the 10-dataset benchmark,
which is not clearly better than CLAP with sentences alone.

![Score on the new setup while fine-tuning on the others](results/fine_tuning_curve.png)

## 5. Learning from scratch: the surface, not the family

We then trained a small encoder from scratch, with a self-supervised (JEPA) objective, on recordings of the same
texture touched by different people. It learns to recognise the surface rather than the person, and this carries
over to devices it has never seen. Frozen, it finds another recording of the same surface on 8 other datasets 0.77
of the time, against 0.33 by chance. Averaging several short windows before the training loss helps clearly: on
people and textures never seen in training, it picks the right texture 0.70 of the time (chance 0.33).

But it does not group surfaces by family, even within one device, and on a new device it does no better than a
random network for the family. Details and confidence intervals are in the [notebooks](jepa/README.md).

![Devillard, new people and new textures](docs/new_people_new_textures.png)

<p align="center"><img src="docs/identity_vs_family.png" width="480" alt="Gain over a random CNN: surface identity vs family, same vs different device"></p>

## 6. Two labeled surfaces per family are enough

If we label two surfaces per family on the new setup and train a small classifier on frozen BEATs vectors, we get
0.64 on a locked test, against 0.42 with no label. Data from the other setups does not help here either. Choosing
which surfaces to label with k-means, and adding taps to the scrapes, help more.

![A few labeled surfaces of the new setup](results/few_labels_locked_test.png)

## 7. Friction crosses setups better than families do

Instead of a family we predict a measured quantity. A model trained on steel-tip vibrations ranks the surfaces of a
bare-finger dataset by friction (rank correlation 0.59 and 0.52, and 0.87 on a second dataset), with no label of the
new setup. It fails with sound and on the machine dataset, and mostly follows the vibration level and the speed of
the gesture, so this part is exploratory.

## What does not work

- **Family on a new setup.** Nothing we trained is clearly above CLAP compared with sentences (0.50). Our
  from-scratch encoder stays at the level of a random network for the family.
- **Some datasets.** Cluster, SENS3 and TUM stay below 0.40 with every method. The phones change the most from one
  method to the next.
- **Matching across devices.** The same material recorded by two devices (LMT69 and LMT108) is found only at chance
  by our from-scratch encoder.

The main tests of sections 3 to 6 had their pass marks written down before the run. Sections 1, 2 and 7 are
exploratory.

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
