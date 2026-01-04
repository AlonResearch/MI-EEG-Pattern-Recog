# MI-EEG Motor Imagery Classification

Motor-imagery EEG trials from the MI3 dataset are classified with lightweight LENet variants. Two models are available:

- **LENet (Conv-only classifier block)** architecture.
- **LENet_FCL (Full connected layer)** archtecture.

Training, evaluation, and visualization live in `Notebooks/'datasetname'_'modelname'.ipynb`. Saved weights for the most recent training run of each model are stored under `ModelWeights/` as `'Modelname'_'datasetname'.pth`.

## Environment

- Python 3.11 (managed with [uv](https://docs.astral.sh/uv/))
- PyTorch 2.5.1+cu124 (CUDA 12.4), torchvision 0.20+, torchaudio 2.5+
- NumPy 2.1, pandas 2.2, SciPy 1.13, scikit-learn 1.5, matplotlib 3.9

All dependencies are pinned in `pyproject.toml` / `uv.lock` for reproducibility.

## Setup

1. **Clone the repository:**
	```bash
	git clone https://github.com/AlonResearch/MI-EEG-Pattern-Recog.git
	```

2. **Navigate to the project folder:**
	```bash
	cd MI-EEG-Pattern-Recog
	```
	
	**Or open the folder in your IDE:**
	- **VS Code:** `code MI-EEG-Pattern-Recog` or File → Open Folder
	- **PyCharm:** File → Open → select the `MI-EEG-Pattern-Recog` folder
	- **Terminal/Command Prompt:** Simply `cd` into the directory as shown above

3. **Install uv (once):** 
	```bash
	pip install uv
	```

4. **Sync the environment:**
	```bash
	uv sync
	```

5. **Activate the virtualenv (optional):** `uv venv && uv pip install -r requirements.txt` is not required; you can run commands via `uv run` directly.

6. **Verify CUDA:**
	```bash
	uv run python - <<'PY'
	import torch
	print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))
	PY
	```

7. **Download the MI3 dataset:**

	The MI3 dataset is published in the paper [*A large electroencephalographic motor imagery dataset for electroencephalographic brain computer interfaces*](https://www.nature.com/articles/s41597-020-0535-2) (Cho et al., 2017). The raw data is hosted on **Harvard Dataverse**.

	**Steps to download:**
	1. Visit the Nature Scientific Data article: [https://www.nature.com/articles/s41597-020-0535-2](https://www.nature.com/articles/s41597-020-0535-2)
	2. In the **Data Records** section, follow the link to the Harvard Dataverse repository or go directly to the DOI: [https://doi.org/10.7910/DVN/RBN3XG](https://doi.org/10.7910/DVN/RBN3XG)
	3. On the Harvard Dataverse page, you'll see a list of files organized by subject. Locate **subject 011** files:
		- Scroll through the file list or use the search box to filter by "sub-011"
		- Find the raw CNT files for sessions 01 and 02:
			- `sub-011_ses-01_task-motorimagery_eeg.cnt`
			- `sub-011_ses-02_task-motorimagery_eeg.cnt`
	4. Download each file:
		- Click on the filename to view file details
		- Click the **Download** button (you may need to accept terms of use)
		- Alternatively, click the checkbox next to each file and use the **Download** button at the top to download multiple files at once
	5. Create the required directory structure in your project folder:
		```bash
		mkdir -p Datasets/MI3/sourcedata/sub-011/ses-01/eeg
		mkdir -p Datasets/MI3/sourcedata/sub-011/ses-02/eeg
		```
	6. Place the downloaded files in the following directory structure:
		```
		MI-EEG-Pattern-Recog/
		└── Datasets/
			└── MI3/
				└── sourcedata/
					└── sub-011/
						├── ses-01/
						│   └── eeg/
						│       └── sub-011_ses-01_task-motorimagery_eeg.cnt
						└── ses-02/
							└── eeg/
								└── sub-011_ses-02_task-motorimagery_eeg.cnt
		```
	
	**Note:** Pre-processed derivative files (`sub-011_eeg.mat`, `sub-011_eeg90hz.mat`) are already included in `Datasets/MI3/derivatives/` for immediate use. You only need to download the raw CNT files if you plan to re-run the MATLAB preprocessing scripts.

## Dataset layout

The repository expects the MI3 BIDS derivative files under `Datasets/MI3`:

- `Datasets/MI3/derivatives/sub-011_eeg.mat` and `sub-011_eeg90hz.mat` – cleaned tensors generated from the bundled MATLAB script.
- `Datasets/MI3/sourcedata/sub-011/ses-0Y/eeg/*.cnt` – raw CNT acquisitions for the single retained subject (used for re-exporting derivatives).

- If you place the MI3 derivatives elsewhere, adjust the path in Cell 6 ("Loading the data") of the notebook.

## Preprocessing scripts

- Raw-to-mat conversion lives in the MATLAB `.m` utilities bundled within the dataset folder (see [Datasets/MI3/code](Datasets/MI3/code)).

- Dataset-specific READMEs inside `Datasets/**` document channel mapping, filtering, and export parameters (e.g., [Datasets/MI3/README.md](Datasets/MI3/README.md)). Follow those instructions before training.

## Running experiments

1. **Launch VS Code / Jupyter** and open `Notebooks/MI3_CNN.ipynb`.
2. Run Cells 1–3 to validate the GPU environment.
3. Cell 4 defines helper functions (`data_loader`, `train_ann`, etc.). Rerun it after any edits.
4. Cell 5 instantiates the LENet and LENet_FCL architectures (PyTorch modules).
5. Cell 6 loads and balances the MI3 dataset (optional `REDUCE_REST` knob to undersample the rest class).
6. Cells 7–8 train the LENet/LENet_FCL variants. Hyperparameters (epochs, batch size, dropout) are declared at the top of each cell.
7. Cell 9 evaluates both models, and Cell 10 renders color-coded confusion matrices plus a summary table.

Weights are saved automatically via `torch.save(..., 'ModelWeights/lenet_*.pth')` for later inference.