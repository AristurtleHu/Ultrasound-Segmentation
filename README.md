# EE180 Fall Homework 3

Due: December 2, 23:59.

Start with `EE180_Fall_Homework_3.pdf`. The assignment states the tasks; `EVALUATION_PROTOCOL.md` defines the shared metric and reporting conventions.

```text
EE180_Fall_Homework_3.pdf
EVALUATION_PROTOCOL.md
codes/q2_chan_vese.py    supplied Chan-Vese solver for Question 2
data/q1/                  sea-star image and reference mask
data/q2/                  Great Lakes image, reference mask, and initializations
data/q3/cv/               20 labeled thyroid-ultrasound images and fixed folds
data/q3/held_out/         four unlabeled thyroid-ultrasound images
data/q3/README.md         Q3 data notes and output mask names
predictions/q3_held_out/  output directory for the four final ensemble masks
```

Use MATLAB or Python and any standard image-processing library. Keep the directory structure unchanged, use relative paths, and include brief instructions for reproducing your results.

Question 2 uses the supplied Python solver so that its initialization and
numerical settings are consistent across submissions. The solver requires
`numpy` and `scikit-image` and expects a 2D grayscale image. Call
`segment_water(image, initial_mask, mu)` for the twelve reported runs; it
returns the final lower-mean water mask and the energy history for a run of at
most 500 iterations.
For the contour-evolution figure, `segment_water_evolution(image,
initial_mask, mu, checkpoints=(0, 50, 100, 200, 500))` returns
`(iteration, water_mask)` snapshots from the same fixed trajectory. The twelve
reported runs must keep the default `segment_water` settings.

The thyroid-ultrasound images are already displayed in the required orientation. Keep `data/q3/cv/folds.csv` unchanged, preserve each image's native size, and save the four majority-vote masks in `predictions/q3_held_out/` as binary PNG files with values 0 and 255. Name them `test01_mask.png`, `test02_mask.png`, `test03_mask.png`, and `test04_mask.png`; see `data/q3/README.md` for details.

Submit `EE180-ID-Name-hw3.zip` containing `codes/`, `image/`, `predictions/q3_held_out/`, and `report-ID-Name-hw3.pdf`.

## Reproduction (completed homework)

Environment: Python 3.14 with NumPy, SciPy, scikit-image, Matplotlib and
Pillow (`codes/requirements.txt`).  From the repository root run:

```text
python codes/q1_edges.py        # Q1 metrics, edge maps, masks, stage figure
python codes/q2_experiments.py  # Q2 twelve runs, metrics, evolution/energy
python codes/q3_thyroid.py      # Q3 folds, held-out masks, agreement figure
python codes/make_report.py     # build report-ID-Name-hw3.pdf
python codes/test_common.py     # optional metric self-check
```

Outputs are written to `results/` (CSV tables and fold predictions),
`image/` (report figures), and `predictions/q3_held_out/` (four binary masks
with values 0 and 255 at native size).  The report placeholder
`report-ID-Name-hw3.pdf` should be renamed with the student's ID and name
before submission; the same applies to the ZIP archive name.

The metric self-check can be run without any data: `python codes/test_common.py`.
