# Q3 thyroid-ultrasound data

`cv/` contains 20 labeled images grouped into five fixed folds. The file
`cv/folds.csv` keeps frames from the same `subject_id` in the same fold.

`held_out/` contains four unlabeled images from two subjects. After fold-wise
parameter selection, run all five retained pipelines on each image and combine
their binary predictions as defined in `EVALUATION_PROTOCOL.md`.

All images are de-identified 8-bit grayscale PNGs. CV masks are binary PNGs
with values 0 and 255. Images have different native sizes; final predictions
must be returned at the corresponding native size. Name the four ensemble
masks `test01_mask.png`, `test02_mask.png`, `test03_mask.png`, and
`test04_mask.png`, matching the `case_id` values in `held_out/cases.csv`.

All supplied ultrasound images and CV masks have already been rotated 90
degrees clockwise. No additional rotation is required.
