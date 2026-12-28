# Dataset plan

## Scope and labels

The first detector will use two object classes, `flame` and `person`, matching `configs/project.yaml`. The project will first test the narrower and observable question of whether a visible flame remains in the calibrated stove/work zone while a person is absent. A frame detector cannot establish that a pot is dry, so the system and report must describe this as unattended-flame risk warning.

Each annotated image uses YOLO detection labels. For temporal evaluation, each clip also needs a separate scene record with the session ID, timestamp, stove-zone calibration ID, flame visibility, person-in-work-zone status, camera validity, and any alert ground truth. Do not infer the ground truth from the model prediction.

## Public source candidates

### Previously inspected candidate: Kitchen Safety System

The selected first candidate is Roboflow Universe's `diploma-2023/kitchen-safety-system`, version 9. The public project page reports CC BY 4.0, 15 classes, and a v9 export containing 7,732 images at 640×360 with stretch resizing. The listed labels include `fire`, `human`, `Smoke`, `Steam`, `gas`, `open_pot`, `closed_pot`, and boiling-pot variants. This makes it a useful pilot source for testing kitchen-scene annotation and a possible `fire`/`human` subset. It is not yet an accepted training dataset: the project description is absent, `fire` is not confirmed to mean a gas-cooktop flame, and the public page's label set does not establish the target camera domain or dry-boil ground truth. Roboflow also displays metrics for a hosted model, but those are not measurements from this project's downloaded data, code, or evaluation protocol and must not be reported as project results.

Before training, export v9 from the official Roboflow page in YOLO format through the normal download flow. Keep the downloaded archive in `data/incoming/`, record the exact export date and attribution, and audit image/label pairs, label frequencies, duplicates, split leakage, and representative examples. Do not silently merge `fire`, `Smoke`, `Steam`, or pot-state classes. The current system's first target remains visible flame/fire candidate plus person, with any label mapping documented and manually reviewed. If the export flow requires an account/API key, the user should download it from the provider and place the archive locally; credentials must not be shared in chat or Git.

Public source: https://universe.roboflow.com/diploma-2023/kitchen-safety-system

### Current kitchen-scene flame candidate: gc_kitchen_annotation v6

The user downloaded `gc_kitchen_annotation` v6 as a YOLOv8 ZIP. It is extracted at `data/raw/gc_kitchen_annotation_v6_yolov8/`. The export has 5,346 images, 5,346 paired labels, and four classes: `flame-reflection`, `flame-under-pot`, `gas-stove-flame`, and `no-flame`. Its public project/export metadata identifies CC BY 4.0. See `docs/dataset_audit_gc_kitchen_v6.md` for counts, integrity checks, representative sample review, and the split-leakage findings.

The dataset is now the preferred public pilot source for visible gas-cooktop flame detection. A pHash audit found many near-neighbor images across the published train/valid/test splits. Therefore the supplied test split must not be presented as independent scene-level generalization evidence. Use it for a pilot and diagnostic evaluation only. Prefer an independently recorded, safely collected project test set grouped by date/session for headline evaluation. If such data are unavailable, label generalization and unattended-risk evaluation as unverified.

The pilot mapping is explicit in `scripts/prepare_gc_kitchen.py`. `gas-stove-flame` and `flame-under-pot` map to visible `flame`. `flame-reflection` and `no-flame` remain distinct classes so the model can learn the principal visual confusion and unlit-burner state. All source boxes are preserved in the transformation, and a local manifest records each image and its mapping. Review the mapped boxes against source images before treating model results as final. The export contains no person class, pot dryness, temperature, or unattended-duration ground truth.

Prepare the local pilot with `python scripts/prepare_gc_kitchen.py`. The resulting dataset has `flame`, `flame-reflection`, and `no-flame` classes, preserves the published source split membership, and is audited before training. Because the original split has near-duplicate cross-split risk, the default training run reports validation results only. The published test split can be evaluated with `--evaluate-published-test` for exploratory diagnostics, never as independent scene-level evidence. The resulting flame model has no person class. The runtime combines it with the local COCO person model when custom flame weights are selected.

`Kitchen Safety` lists flame, smoke, spill, burner, and safe classes and also reports CC BY 4.0. It is a secondary candidate, but the current project does not need it before reviewing and piloting the downloaded v6 dataset.

Sources: <https://universe.roboflow.com/sojib-ldk6u/gc_kitchen_annotation> and <https://universe.roboflow.com/kitchensafety/kitchen-safety-w3pai>

For `gc_kitchen_annotation`, class frequencies and file integrity have been audited, and representative samples show commercial kitchen stove scenes. The exact label semantics and deployment-camera domain still need careful validation. Keep the four-class source labels intact until any documented conversion is made.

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
