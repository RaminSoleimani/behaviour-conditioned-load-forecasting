# LCL raw data preparation

This procedure constructs the annual household consumption matrices used in the LCL-Std and LCL-dToU experiments. The original interval-reading dataset is obtained separately and is not distributed with this repository.

## 1. Data acquisition

- Dataset: SmartMeter Energy Consumption Data in London Households.
- Author: UK Power Networks (Low Carbon London project).
- Dataset record: https://data.london.gov.uk/dataset/smartmeter-energy-consumption-data-in-london-households-vqm0d
- Resource: `low-carbon-london-data-168-files` (ZIP containing 168 CSV files).
- Licence listed by the London Datastore: Creative Commons Attribution.

Download the partitioned ZIP resource from the London Datastore. The archive can be read directly without extraction. Retain the original CSV filenames and column headers, including `LCLid`, `stdorToU`, `DateTime` and `KWH/hh (per half hour) ` (with its trailing space). The local archive used for the verification was named `Partitioned LCL Data (2).zip`. The original archive's SHA-256 checksum was not recorded; the download itself has not been independently tested. Record the archive checksum and software versions for subsequent runs.

## 2. Matrix construction

| Parameter | Value |
|---|---|
| Calendar year | 2013 |
| Consumption unit | kWh per half-hour observation |
| Annual timestamp grid | 17,520 half-hour slots |
| Cohorts | LCL-Std (`Std`) and LCL-dToU (`ToU`) |
| Households per cohort | 400 |
| Selection seed | 42 (NumPy `default_rng`, independently for each cohort) |
| Sampling | Without replacement |
| CSV chunk size | 250,000 rows |
| Maximum missing slots per eligible household | 1 |

Households are screened for valid half-hour timestamps, finite non-negative consumption, duplicate consistency and coverage of the annual grid. Identical duplicate records are collapsed. Households with conflicting duplicate measurements are excluded. The candidate pools are ordered by household identifier before sampling, and selected identifiers are sorted. Zero-consumption periods are retained; neither consumption patterns nor forecasting performance are used for household selection.

The single missing interval, where present, is filled using the immediately preceding observed half-hour value. The next observation is recorded for diagnostic purposes only and is not used in imputation. All observed values are retained. The final matrices contain 17,520 observations for each of the 400 households in each cohort.

## 3. Execution

Place `LCL_Raw_Data_Preparation.py` in the repository root alongside `LCL_Data_Preprocessing.ipynb`. From the repository root, install NumPy and pandas in an existing Python environment if required:

```bash
python -m pip install numpy pandas
```

The script scans the archive in successive stages. The duplicate-consistency audit retains approximately 78 million candidate records in memory; sufficient RAM and disk space are required. No GPU is needed. A high-memory environment is recommended. The software versions used for the full verification run were not recorded in the executed notebook.

Example command (replace the input path with the downloaded ZIP location):

```bash
python LCL_Raw_Data_Preparation.py --input data/lcl_raw_preparation/low-carbon-london-data-168-files.zip --output-dir data/lcl_raw_reconstruction --reference .
```

`--output-dir` must refer to a new directory. Existing files are not overwritten. `--reference` specifies the repository root containing the two annual matrices, pre-imputation matrices and selected household lists. Omit this argument if the reference artifacts are unavailable; the reconstruction and internal checks still run.

For Colab, mount Google Drive, change the working directory to the repository, and run the same command with `!python` and the appropriate input path.

## 4. Outputs and verification

The output directory contains the household completeness and duplicate-consistency audits, selected household lists and selection summary, pre-imputation and final matrices, missing-timestamp reports and imputation logs. The final matrices are:

- `matrices/LCL_matrix_2013_400users_Std.csv`
- `matrices/LCL_matrix_2013_400users_dToU.csv`

When `--reference` is supplied, the script compares both selected household lists and both versions of each annual matrix against the corresponding repository artifacts. Numerical equality does not imply identical CSV bytes.

The raw-data preparation procedure was independently re-executed from the complete 168-file archive. The eligibility audit matched the saved audit, and the reconstructed household selections and matrices matched the reference artifacts. The following results were obtained:

| Verification | LCL-Std | LCL-dToU |
|---|---:|---:|
| Eligible households | 1,821 | 478 |
| Selected households | 400 | 400 |
| Selected households with no missing slots | 189 | 206 |
| Imputed observations | 211 | 194 |
| Originally observed values modified | 0 | 0 |
| Pre-imputation matrix agreement | Exact | Exact |
| Final matrix dimensions | 17,520 × 400 | 17,520 × 400 |
| Household identifiers and order | Exact match | Exact match |
| Timestamps and order | Exact match | Exact match |
| Consumption values | Exact match | Exact match |
| Maximum absolute difference | 0.0 | 0.0 |

The script retains the computational stages from the verified notebook, organised into functions with portable paths and optional reference comparison. The full raw-archive verification was performed using the notebook, not this command-line interface.

## 5. Subsequent preprocessing

`LCL_Data_Preprocessing.ipynb` starts from the reference annual matrices and reproduces the household-disjoint splits, annual normalisation, profiles, behavioural labels and datasets for both cohorts. The default verification run uses the saved training-only K-means models. The household selection and later household-disjoint partitioning are distinct procedures, although both use seed 42.

If the reference matrices are already available, raw-data reconstruction is optional. Retain the reference artifacts for the notebook's numerical verification. Reconstructed files are not automatically substituted for repository inputs.

## 6. Attribution and distribution

Source data: UK Power Networks, *SmartMeter Energy Consumption Data in London Households*, London Datastore. The catalogue lists a Creative Commons Attribution licence. The annual matrices are derived through calendar-year filtering, data-quality screening, duplicate handling, household sampling and limited forward-fill imputation. Cite the source and identify these modifications when distributing derived data. Confirm the applicable licence conditions before public redistribution. The original ZIP is not bundled with the repository.
