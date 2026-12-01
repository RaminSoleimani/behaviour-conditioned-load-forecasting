# SGSC raw data preparation

This procedure constructs the annual household consumption matrix used in the SGSC experiments. The original interval-reading dataset is obtained separately and is not distributed with this repository.

## 1. Data acquisition

- Dataset: Smart-Grid Smart-City Customer Trial Data (2010–2014).
- Resource: Electricity Use Interval Reading.
- Publisher: Australian Government Department of Climate Change, Energy, the Environment and Water (data.gov.au).
- Dataset record: https://researchdata.edu.au/smart-grid-smart-trial-data/3796213
- Government dataset landing page: https://data.gov.au/data/dataset/4e21dea3-9b87-4610-94c7-15a8a77907ef
- Historical resource page: https://data.gov.au/dataset/ds-dga-4e21dea3-9b87-4610-94c7-15a8a77907ef/distribution/dist-dga-b71eb954-196a-4901-82fd-69b17f88521e/details
- Historical archive URL: https://datagovau.s3-ap-southeast-2.amazonaws.com/CDINTERVALREADINGALLNOQUOTES.csv.7z (documented in [gravitas data preparation code](https://rdrr.io/github/Sayani07/gravitas/src/data-raw/smart_meter10.R); download availability not verified).
- Licence listed in the dataset record: [Creative Commons Attribution 3.0 Australia](https://creativecommons.org/licenses/by/3.0/au/).

Download the electricity interval-reading resource from the catalogue and extract the archive using a compatible archive utility (e.g. 7-Zip). The original script uses `CD_INTERVAL_READING_ALL_NO_QUOTES.csv`. The input must retain the original row ordering and header names, including the leading space in ` GENERAL_SUPPLY_KWH`. Do not reorder or pre-filter the input. Record the downloaded file's checksum and software versions for future runs. The original raw file's checksum is not available.

## 2. Matrix construction

The script preserves the original selection procedure:

| Parameter | Value |
|---|---|
| Calendar year | 2013 |
| Consumption field | `GENERAL_SUPPLY_KWH` |
| Household count | 400 |
| Selection seed | 123 (NumPy `default_rng`) |
| Sampling | Without replacement |
| Timestamp resolution | 30 minutes |
| Date parsing | `dayfirst=False` |
| CSV chunk size | 500,000 rows |
| CSV export precision | Six decimal places |

The timestamp grid is obtained from the observed 2013 timestamps, floored to 30-minute intervals. Households with missing consumption values are excluded. Duplicate household–timestamp readings are averaged within each chunk; duplicates remaining across chunks retain the first occurrence. Households with complete coverage of the observed grid are eligible for sampling. Selected household identifiers are sorted numerically.

The reference matrix contains 17,518 timestamps and 400 households. Its timestamp grid includes a 90-minute gap on 6 October 2013, consistent with the spring daylight-saving transition. No interpolation or fixed calendar grid is introduced.

## 3. Execution

Place `SGSC_Raw_Data_Preparation.py` in the repository root alongside `SGSC_Data_Preprocessing.ipynb`, or adjust the script path below. From the repository root, install NumPy and pandas in an existing Python environment if required:

```bash
python -m pip install numpy pandas
```

The script scans the input three times and materialises candidate readings and a wide matrix in memory. Sufficient disk space and RAM are required; no GPU is needed. The original dependency versions are not established.

Example command (replace the input path with the extracted CSV location):

```bash
python SGSC_Raw_Data_Preparation.py --input data/sgsc/raw/CD_INTERVAL_READING_ALL_NO_QUOTES.csv --output-dir data/sgsc/raw_reconstruction --reference data/sgsc/preprocessing/SGSC_matrix_2013_400users.csv
```

`--output-dir` must refer to a new directory. Existing artifacts are not overwritten. Omit `--reference` if the reference matrix is unavailable; this runs the construction and dimension checks only.

For Colab, mount Google Drive, change the working directory to the shared repository, and run the same command with `!python` and the appropriate input path.

## 4. Outputs and verification

- `SGSC_selected_users_2013.csv`: sampled household identifiers.
- `SGSC_matrix_2013_400users.csv.gz`: annual consumption matrix.

When the reference matrix is supplied, the script verifies its SHA-256 checksum against the experiment manifest and checks the reconstructed household identifiers, timestamp ordering and consumption values after the original six-decimal export. A successful comparison establishes numerical equality, not necessarily identical CSV bytes.

Expected reference SHA-256 (uncompressed experimental matrix):

```
0767365fcb1760b41f705dc8bf6b4e38ac7a92d729fcc93f6b7b0267bb00f7b5
```

The raw-to-matrix stage has not been re-executed on the full original interval file. The reference dimensions and checksum are established by the experiment manifest. Exact reproduction from the upstream records remains to be verified.

## 5. Subsequent preprocessing

`SGSC_Data_Preprocessing.ipynb` starts from the reference annual matrix and reproduces the household-disjoint split, annual normalisation, profiles, behavioural labels and dataset bundle. The default verification run uses the saved K-means model. Household selection (seed 123) and the later household-disjoint split (seed 42) are distinct procedures.

If the reference matrix is already available, the raw-data reconstruction stage is optional. Retain the original reference file for the notebook's checksum checks. The reconstructed gzip file is not automatically substituted for that reference, even after a successful numerical comparison, because CSV serialization may differ.

## 6. Attribution and distribution

Source data: Australian Government Department of Climate Change, Energy, the Environment and Water, *Smart-Grid Smart-City Customer Trial Data*, Electricity Use Interval Reading, data.gov.au. The catalogue lists CC BY 3.0 Australia. The matrix is derived by calendar-year filtering, duplicate handling, completeness screening and household sampling. Cite the source dataset and identify these modifications when distributing derived data. The original interval archive is not bundled with this repository.
