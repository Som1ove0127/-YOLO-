# Dataset plan

## Scope and labels

The first detector will use two object classes, `flame` and `person`, matching `configs/project.yaml`. The project will first test the narrower and observable question of whether a visible flame remains in the calibrated stove/work zone while a person is absent. A frame detector cannot establish that a pot is dry, so the system and report must describe this as unattended-flame risk warning.

Each annotated image uses YOLO detection labels. For temporal evaluation, each clip also needs a separate scene record with the session ID, timestamp, stove-zone calibration ID, flame visibility, person-in-work-zone status, camera validity, and any alert ground truth. Do not infer the ground truth from the model prediction.

## Public source candidates

### Kitchen-scene flame annotations

Two Roboflow Universe projects are closer to the target domain than general fire footage. `gc_kitchen_annotation` currently lists 2,006 images across six versions, with `gas-stove-flame`, `flame-under-pot`, `flame-reflection`, and `no-flame` classes. Its page reports CC BY 4.0. `Kitchen Safety` lists 840 images in its project overview and a version 2 containing 1,357 images, with flame, smoke, spill, burner, and safe classes. It also reports CC BY 4.0. Both pages have little dataset documentation, so treat them as candidates only until the exact version, image/label pairs, duplicate rate, class definitions, and license attribution are manually audited.

Sources: <https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation> and <https://universe.roboflow.com/kitchensafety/kitchen-safety-w3pai>

For `gc_kitchen_annotation`, the likely target mapping is `gas-stove-flame` to `flame`. `flame-reflection` is valuable as a hard-negative category and must not be merged into `flame`. `no-flame` is a scene-level negative and should not become a YOLO object class. `flame-under-pot` needs visual inspection to decide whether its box geometry and intended meaning match this project.

### D-Fire

The D-Fire repository provides over 21,000 fire/smoke images and YOLO-format boxes. It is useful as an auxiliary source for general fire appearance and hard negative examples. Its collection includes images from surveillance, web, and other public datasets, so it is not a substitute for the target camera's small indoor gas flame footage. The repository marks its collection CC0, while also warning that some included images remain subject to their original providers' terms. Preserve the source and attribution record for any selected subset.

Source: <https://github.com/gaia-solutions-on-demand/DFireDataset>

### NIST cooktop sensor experiments

NIST publishes sensor time series from 60 cooktop experiments, including unattended cooking and normal cooking. This is useful for background research and for understanding experimental conditions. It is not a YOLO image dataset and should not be counted as visual training data.

Source: <https://catalog.data.gov/dataset/time-series-data-from-sensors-in-the-duct-above-a-kitchen-cooktop-during-normal-cooking-an>

NIST also describes the FiSS cooking-fire prediction study, which used video from 30 full-scale kitchen fire experiments. It is a relevant research reference, but this project must not assume those videos are downloadable training data without checking the publication's data access and reuse terms.

Source: <https://www.nist.gov/publications/finding-signal-smoke-real-time-unattended-fire-prevention-system-using-3d-convolutional>

## Project-specific collection

The target camera should be fixed before the main collection. Use ordinary, supervised cooking and non-cooking scenes. Do not create an unattended flame or deliberately dry-boil cookware to obtain examples. Useful safe conditions include:

- flame on with a person cooking in the work zone
- flame off, with and without a person nearby
- a person walking past the stove without cooking
- normal cookware, reflections, steam, and lighting changes
- partial occlusion and camera interruptions, recorded as system conditions rather than positive flame examples

If the final thesis needs claims about dry-boil detection, that is a separate sensing and ground-truth problem. It needs safe supervised experiments and an independent measurement method. The current vision-only project must not make that claim.

## Split and quality controls

- Split by recording session or day, not by adjacent extracted frames. This reduces near-duplicate leakage across train, validation, and test.
- Keep a source manifest with source name, source URL, license/terms checked, download date, original file ID, and any transformations.
- Run duplicate and near-duplicate checks before splitting.
- Inspect sampled labels for missing flame boxes, loose person boxes, and inconsistent zone decisions.
- Keep the final test split frozen until model and threshold decisions are complete.
- Record class counts, session counts, camera position, resolution, and exclusion reasons before training.

## Local directory convention

Do not commit raw images, video, labels, trained weights, or personal camera footage to Git. Keep them in ignored local paths:

```text
data/
├── raw/                 # source files, never committed
├── annotations/         # YOLO labels and sequence records, never committed
├── processed/           # prepared train/val/test folders, never committed
└── manifests/           # local source and split manifests, review before sharing
```

The repository may contain small synthetic fixtures and scripts that test data handling without including real household imagery.
