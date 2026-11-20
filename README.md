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
