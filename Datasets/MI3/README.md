# MI3 Dataset Card

Dataset documentation for the MI3 motor-imagery EEG subset used in this repository.

## Summary

- Name: MI3 (motor imagery EEG)
- Subjects: 25
- Classes: 3 (`Rest`, `Elbow`, `Hand`)
- Task: 3-class motor-imagery classification
- Typical training input: subject-level `.mat` files in `derivatives/`

Reference publication and release:
- https://www.nature.com/articles/s41597-020-0535-2
- https://doi.org/10.7910/DVN/RBN3XG

## Folder Contents

```text
MI3/
├── dataset_description.json
├── participants.json
├── participants.tsv
├── task-motorimagery_*.json/.tsv
├── code/
│   ├── MI3_process.m
│   ├── channel_dict.ced
│   └── Customchannel_dict.ced
└── derivatives/
    ├── sub-001_eeg200hz.mat
    ├── ...
    └── sub-025_eeg200hz.mat
```

## Preprocessed Derivatives Download (200Hz)

The preprocessed MI3 derivative files at 200Hz (formatted for the notebook data loaders) can be downloaded from:

- https://drive.google.com/drive/folders/19c4yGRKv47XKby7k4ymT3Ne1zlw_XVQV?usp=sharing

After download, place the `.mat` files in:

- `Datasets/MI3/derivatives/`

## File Contract Used by Notebooks

Each derivative file is expected to include:

- `all_data`: EEG tensor (loaded into `(N, C, T)` by notebook loaders)
- `all_label`: labels vector `(N,)`

Class encoding used across notebook pipelines:

- `0 = Rest`
- `1 = Elbow`
- `2 = Hand`

## Preprocessing (Optional)

Only required if regenerating derivatives from raw CNT files.

Main script:

- `code/MI3_process.m`

Typical processing steps:

1. Load raw CNT recordings by subject/session.
2. Apply channel mapping using `.ced` files.
3. Filter and re-reference EEG.
4. Run artifact-removal steps in EEGLAB workflow.
5. Export subject-level `.mat` tensors for model notebooks.

## MATLAB / EEGLAB Dependencies

Install in your EEGLAB environment before running preprocessing:

- EEGLAB core
- Neuroscan CNT import plugin (`neuroscanio`)
- EEGLAB BIDS tools
- BioSig
- AAR plugin

Also confirm the `eeglab_path` value in preprocessing scripts points to your local installation.

## Validation Checklist

- Confirm each `.mat` file includes `all_data` and `all_label`.
- Check that subject files have compatible channel/time dimensions before concatenation.
- Keep class order and label mapping unchanged for cross-model comparability.