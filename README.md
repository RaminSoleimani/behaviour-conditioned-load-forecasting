# Behaviour-Conditioned Neural Processes for Adaptive Residential Short-Term Load Forecasting

This repository contains the implementation, experimental protocols and reference results for the accompanying manuscript, *Behaviour-Conditioned Neural Processes for Adaptive Residential Short-Term Load Forecasting*.

The proposed Behaviour-Conditioned Neural Process (BCNP) incorporates clustering-derived behavioural information into a context-conditioned probabilistic forecasting model. The experiments assess forecasting performance, behavioural conditioning, sensitivity to the number of behavioural groups and computational efficiency.

## 1. Repository structure

```text
behaviour-conditioned-load-forecasting/
├── configs/          # Experiment configurations and checkpoint selection records
├── data/             # Prepared datasets and preprocessing reference artifacts (separate archive)
├── models/           # Selected model checkpoints and fitted baselines (release archive)
├── notebooks/        # Data preparation, training, evaluation and analysis
├── results/          # Reference results and reproduction outputs
├── DATA_ATTRIBUTION.md # Dataset sources, licences and attribution
├── SHA256SUMS.txt    # Archive integrity checksums
├── requirements.txt  # Direct scientific Python dependencies
└── README.md
```

The structure above represents the complete reproduction workspace after extraction of the required archives. The `data/` and `models/` directories are excluded from the Git history. See Section 6 for artifact availability. The `data/`, `models/` and `results/` directories are organised by dataset or experiment. The SGSC K=3 checkpoint is shared across the main evaluation and sensitivity analyses; a separate copy is not required.

## 2. Environment

The notebooks were developed and evaluated in Google Colab. A GPU runtime is recommended for neural model evaluation and training and is required for the GPU timing benchmark. Raw-data preparation and preprocessing verification do not require a GPU, but raw-data preparation requires sufficient memory and disk space.

The direct scientific Python dependencies are listed in `requirements.txt`. For a compatible Python environment, install them with:

```bash
python -m pip install -r requirements.txt
```

Select a PyTorch build appropriate for the available hardware using the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). Recorded reproduction runs used PyTorch 2.14.1 with CPU and CUDA 13.0 builds, scikit-learn 1.6.1 and NeuralForecast 3.2.1. The preprocessing runs recorded NumPy 2.4.6 and pandas 2.2.3. The requirements file is a direct dependency list, not a complete environment lock; installation in a clean environment has not yet been verified. Colab provides the notebook runtime and display utilities. Outside Colab, a Jupyter-compatible environment is required and Colab-specific setup cells may require adjustment.

### Project paths

In Colab, place the repository under `MyDrive/behaviour-conditioned-load-forecasting` and mount Google Drive:

```python
from google.colab import drive
drive.mount('/content/drive')
```

The default project location is `/content/drive/MyDrive/behaviour-conditioned-load-forecasting`. For other locations, adjust the path configuration in the notebook's first code section. The preprocessing and main training notebooks support `BCANP_PROJECT_ROOT`; other analysis notebooks use their own project-path variables or explicit paths. The LCL training notebooks also support `BCANP_OUTPUT_ROOT` for a separate writable output location.

## 3. Datasets and preprocessing

The experiments use the 2013 records of the following smart-meter datasets:

| Dataset | Cohort | Households |
|---|---|---:|
| Smart-Grid Smart-City (SGSC) | Residential customers | 400 |
| Low Carbon London (LCL-Std) | Standard tariff | 400 |
| Low Carbon London (LCL-dToU) | Dynamic time-of-use tariff | 400 |

Each cohort uses a household-disjoint training, validation and test split of 280, 60 and 60 households, respectively. Consumption is normalised using household-level annual statistics. Profiles contain 104 observations with a stride of 48 observations. Behavioural groups are obtained using K-means fitted only on training profiles (K=3 for the main experiments).

### Raw-data preparation

The original smart-meter archives are obtained separately from their data providers. Data acquisition, household selection, matrix construction and verification are documented in:

- [SGSC raw-data preparation](notebooks/SGSC_Raw_Data_Preparation.md) ([Python script](notebooks/SGSC_Raw_Data_Preparation.py)).
- [LCL raw-data preparation](notebooks/LCL_Raw_Data_Preparation.md) ([Python script](notebooks/LCL_Raw_Data_Preparation.py)).

Use the script paths relative to `notebooks/` when running the commands from the repository root. The raw-data algorithms have been independently checked against the experimental matrices; the portable command-line scripts have not been independently executed on the full raw archives.

### Profile and dataset construction

Run `SGSC_Data_Preprocessing.ipynb` or `LCL_Data_Preprocessing.ipynb` in `notebooks/` to verify the prepared profiles, behavioural labels and dataset objects against the reference artifacts. The LCL notebook processes both tariff cohorts independently.

The default settings are `EXPORT_REBUILT = False` and `RUN_REFIT_AUDIT = False`. These settings use the saved K-means models and verify the reconstructed artifacts without overwriting existing files. Optional export and training-only K-means refitting are provided separately. The default verification workflow requires the reference artifacts; it is not a standalone raw-data-only generation workflow. For full raw-data reconstruction, follow the dataset-specific preparation guides first.

## 4. Experimental notebooks

All notebooks below are located in `notebooks/`.

| Notebook | Purpose |
|---|---|
| [SGSC_Data_Preprocessing.ipynb](notebooks/SGSC_Data_Preprocessing.ipynb) | SGSC profile and dataset verification |
| [LCL_Data_Preprocessing.ipynb](notebooks/LCL_Data_Preprocessing.ipynb) | LCL-Std and LCL-dToU profile and dataset verification |
| [SGSC_Model_Training_and_Evaluation.ipynb](notebooks/SGSC_Model_Training_and_Evaluation.ipynb) | SGSC model training, validation selection and point-forecast evaluation |
| [SGSC_Probabilistic_Evaluation.ipynb](notebooks/SGSC_Probabilistic_Evaluation.ipynb) | SGSC probabilistic forecast evaluation |
| [LCL_Std_Model_Training_and_Evaluation.ipynb](notebooks/LCL_Std_Model_Training_and_Evaluation.ipynb) | LCL-Std point and probabilistic forecast evaluation |
| [LCL_dToU_Model_Training_and_Evaluation.ipynb](notebooks/LCL_dToU_Model_Training_and_Evaluation.ipynb) | LCL-dToU point and probabilistic forecast evaluation |
| [SGSC_Behavioural_Conditioning_Analysis.ipynb](notebooks/SGSC_Behavioural_Conditioning_Analysis.ipynb) | Conditioning interventions and context-inferred behavioural structure |
| [SGSC_K_Sensitivity_Training_Validation.ipynb](notebooks/SGSC_K_Sensitivity_Training_Validation.ipynb) | Model training and validation for K=2–7 |
| [SGSC_K_Sensitivity_Evaluation.ipynb](notebooks/SGSC_K_Sensitivity_Evaluation.ipynb) | Test-set evaluation for K=2–7 |
| [SGSC_Computational_Efficiency.ipynb](notebooks/SGSC_Computational_Efficiency.ipynb) | Parameter counts and GPU forward-pass timing |

## 5. Reproduction workflow

1. Prepare the software environment and obtain the required data and model artifacts as described in Section 6, retaining their relative paths. Reference results are included in `results/`.
2. Run the dataset-specific preprocessing notebooks to verify the prepared datasets (optional when using the verified dataset files directly).
3. Run the main SGSC and LCL evaluation notebooks with `RUN_MODE = "evaluate_saved"`. The SGSC notebook uses archived evaluation results and selected checkpoints; the LCL notebooks recompute test metrics from saved models.
4. Run `SGSC_Probabilistic_Evaluation.ipynb` to reproduce the SGSC probabilistic results. By default, `USE_VERIFIED_CACHE = True` permits reuse of verified condition-level results. The notebook uses the recorded TFT and DeepAR test metrics.
5. Run the behavioural conditioning and K-sensitivity notebooks for the corresponding analyses. Behavioural interventions use frozen trained parameters. In the K-sensitivity training and validation notebook, `RUN_TRAINING` and `RUN_VALIDATION` are disabled by default; the separate evaluation notebook performs the test-grid evaluation.
6. Run the computational efficiency notebook on a GPU to measure forward-pass execution time. Timing results depend on hardware and software configuration. The GPU benchmark was reproduced on an NVIDIA RTX PRO 6000 Blackwell Server Edition using the recorded protocol. Parameter counts matched Table 10 exactly, and the measured median forward-pass times differed from the reference values by less than 2% for all four models. The [benchmark summary](results/sgsc/computational_efficiency/run_20261202T184851_207204Z/benchmark_summary.csv) and [benchmark protocol](results/sgsc/computational_efficiency/run_20261202T184851_207204Z/benchmark_protocol.json) are retained with the individual timings. The original Table 10 values are retained as reference measurements.

To train new models, use the `retrain` mode in the main training notebooks or enable the relevant optional training controls in the sensitivity notebook. Saved-result reproduction and training from scratch are distinct workflows. Optional retraining, preprocessing export and K-means refitting have not all been independently reverified in the final repository.

### Selected checkpoints

The SGSC BCNP uses `models/k_sensitivity/K3_selected.pt` (EMA weights, epoch 140). The standard ANP uses `models/sgsc/anp/selected_epoch_170.pt` (EMA weights, epoch 170). The LCL notebooks load the selected BCNP raw-weight checkpoint from the corresponding cohort directory (`models/lcl_std/BCNP/film_best_raw.pt` or `models/lcl_dtou/BCNP/film_best_raw.pt`). The K-sensitivity experiments use the fixed checkpoint selection records in `configs/k_sensitivity/`.

### Reference results

Reference results and reproduction outputs are stored in `results/`. These include point and probabilistic forecasting metrics, conditioning analyses, sensitivity results and computational benchmarks. Some notebooks use archived reference results directly; others recompute them from saved models. Use the verification outputs to distinguish exact agreement from small numerical differences. The LCL evaluation runs showed small differences from some manuscript entries; the verification CSV files record these differences.

Run notebooks in a writable copy of the repository, as some notebooks write or update reproduction outputs in `results/`. Preserve the reference data and model artifacts. Only load trusted serialised datasets and models (`.pt`, `.pkl`, `.joblib`, `.ckpt`).

## 6. Data and model availability

The original smart-meter archives are not included. Acquisition instructions are provided in the raw-data preparation guides. Dataset sources, licences and attribution are documented in [DATA_ATTRIBUTION.md](DATA_ATTRIBUTION.md).

### Reproduction artifacts

Large binary artifacts are distributed separately from the Git history through [GitHub Release v1.0.0](https://github.com/RaminSoleimani/behaviour-conditioned-load-forecasting/releases/tag/v1.0.0).

| Archive | Contents | Compressed size |
|---|---|---:|
| [BCNP_Models.zip](https://github.com/RaminSoleimani/behaviour-conditioned-load-forecasting/releases/download/v1.0.0/BCNP_Models.zip) | Selected model checkpoints and fitted baselines | 434.05 MiB |
| [BCNP_Data.zip](https://github.com/RaminSoleimani/behaviour-conditioned-load-forecasting/releases/download/v1.0.0/BCNP_Data.zip) | Prepared datasets and preprocessing reference artifacts | 232.47 MiB |

Access to release assets follows the repository's access permissions. Redistribution of the data artifacts remains subject to applicable source licences and privacy requirements. The code repository alone does not provide the complete saved-model reproduction workflow.

### Download and extraction

Obtain the current source files from the `main` branch and both artifact archives from Release v1.0.0. The source-code snapshot attached to that release predates the final GPU benchmark update. Download the archives into the repository root, alongside `README.md` and `SHA256SUMS.txt`.

The integrity of the downloaded archives can be checked against [SHA256SUMS.txt](SHA256SUMS.txt). On Linux or in Google Colab, when both archives are present, run the following command from the repository root:

```bash
sha256sum -c SHA256SUMS.txt
```

On Windows PowerShell, the hashes can be calculated individually using:

```powershell
Get-FileHash BCNP_Models.zip -Algorithm SHA256
Get-FileHash BCNP_Data.zip -Algorithm SHA256
```

Compare the resulting hashes with the corresponding entries in `SHA256SUMS.txt`. Extract only verified archives. From the repository root, the archives can be extracted using Python:

```bash
python -m zipfile -e BCNP_Models.zip .
python -m zipfile -e BCNP_Data.zip .
```

The archives already contain the top-level `models/` and `data/` directory paths, respectively. Extract into a clean copy of the repository to avoid overwriting existing artifacts. After extraction, the directory structure matches Section 1. In Colab, place the completed workspace at the project location described in Section 2.

Only load serialised artifacts obtained from a trusted source. The raw datasets and their prepared derivatives remain subject to the applicable source data licences.
