"""Construct the annual LCL-Std and LCL-dToU matrices from the source ZIP.

The household eligibility, sampling, matrix construction and imputation
procedures are retained from the verified raw-data reconstruction.
The command-line interface provides portable paths and reference checks.
"""
import argparse
import gc
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


def audit_households(RAW_ARCHIVE, REBUILT_ROOT):
    # ============================================================
    # Household-level 2013 completeness audit
    # ============================================================

    import os
    import json
    import zipfile
    from pathlib import Path

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Paths
    # ------------------------------------------------------------

    LCL_ZIP_PATH = (
        str(RAW_ARCHIVE)
    )

    OUTPUT_DIR = Path(
        str(REBUILT_ROOT)
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    AUDIT_CSV_PATH = (
        OUTPUT_DIR
        / "lcl_2013_household_completeness_audit.csv"
    )

    AUDIT_JSON_PATH = (
        OUTPUT_DIR
        / "lcl_2013_household_completeness_summary.json"
    )

    # ------------------------------------------------------------
    # 2. Expected 2013 half-hour grid
    # ------------------------------------------------------------

    YEAR_START = np.datetime64(
        "2013-01-01T00:00:00",
        "ns",
    )

    YEAR_END = np.datetime64(
        "2014-01-01T00:00:00",
        "ns",
    )

    HALF_HOUR_NS = int(
        30 * 60 * 1_000_000_000
    )

    EXPECTED_SLOTS = (
        365 * 48
    )

    assert EXPECTED_SLOTS == 17520

    # Number of bytes required to represent 17,520 binary slots
    BYTES_PER_USER = (
        EXPECTED_SLOTS + 7
    ) // 8

    # Fast lookup table for counting set bits
    POPCOUNT = np.array(
        [
            bin(i).count("1")
            for i in range(256)
        ],
        dtype=np.uint8,
    )

    print("=" * 80)
    print("LCL 2013 HOUSEHOLD COMPLETENESS AUDIT")
    print("=" * 80)

    print(
        "\nExpected half-hour slots:",
        EXPECTED_SLOTS,
    )

    print(
        "Bitset bytes per household:",
        BYTES_PER_USER,
    )

    # ------------------------------------------------------------
    # 3. Per-household audit storage
    # ------------------------------------------------------------

    household_stats = {}

    def get_household_stats(user_id):

        if user_id not in household_stats:

            household_stats[user_id] = {

                "cohorts": set(),

                "rows_2013": 0,

                "coverage_bits": bytearray(
                    BYTES_PER_USER
                ),

                "duplicate_timestamp_rows": 0,

                "invalid_timestamp_rows": 0,

                "off_grid_timestamp_rows": 0,

                "out_of_range_timestamp_rows": 0,

                "nonfinite_consumption_rows": 0,

                "negative_consumption_rows": 0,

                "min_slot": None,

                "max_slot": None,
            }

        return household_stats[user_id]

    # ------------------------------------------------------------
    # 4. CSV-reading configuration
    # ------------------------------------------------------------

    RAW_VALUE_COLUMN = (
        "KWH/hh (per half hour) "
    )

    USE_COLUMNS = [
        "LCLid",
        "stdorToU",
        "DateTime",
        RAW_VALUE_COLUMN,
    ]

    CHUNK_SIZE = 250_000

    # ------------------------------------------------------------
    # 5. Scan archive sequentially
    # ------------------------------------------------------------

    total_rows_read = 0
    total_2013_rows = 0

    with zipfile.ZipFile(
        LCL_ZIP_PATH,
        "r",
    ) as zf:

        csv_members = sorted(
            [
                info.filename
                for info in zf.infolist()
                if (
                    not info.is_dir()
                    and info.filename.lower().endswith(".csv")
                )
            ]
        )

        print(
            "\nCSV files to scan:",
            len(csv_members),
        )

        assert len(csv_members) == 168

        for file_number, csv_name in enumerate(
            csv_members,
            start=1,
        ):

            with zf.open(
                csv_name,
                "r",
            ) as file:

                reader = pd.read_csv(
                    file,
                    usecols=USE_COLUMNS,
                    chunksize=CHUNK_SIZE,
                    low_memory=False,
                )

                for chunk in reader:

                    total_rows_read += len(
                        chunk
                    )

                    # --------------------------------------------
                    # Standardise column names
                    # --------------------------------------------

                    chunk.columns = [
                        str(c).strip()
                        for c in chunk.columns
                    ]

                    value_column = (
                        "KWH/hh (per half hour)"
                    )

                    # --------------------------------------------
                    # Restrict to calendar year 2013
                    #
                    # String filtering first avoids unnecessarily
                    # parsing timestamps outside 2013.
                    # --------------------------------------------

                    datetime_text = (
                        chunk["DateTime"]
                        .astype("string")
                    )

                    mask_2013 = (
                        datetime_text
                        .str.startswith(
                            "2013-",
                            na=False,
                        )
                        .to_numpy()
                    )

                    if not mask_2013.any():
                        continue

                    sub = (
                        chunk.loc[
                            mask_2013,
                            [
                                "LCLid",
                                "stdorToU",
                                "DateTime",
                                value_column,
                            ],
                        ]
                        .copy()
                    )

                    total_2013_rows += len(
                        sub
                    )

                    # --------------------------------------------
                    # Parse timestamps and consumption
                    # --------------------------------------------

                    sub["parsed_datetime"] = (
                        pd.to_datetime(
                            sub["DateTime"],
                            errors="coerce",
                        )
                    )

                    sub["consumption_numeric"] = (
                        pd.to_numeric(
                            sub[value_column],
                            errors="coerce",
                        )
                    )

                    # --------------------------------------------
                    # Process household groups
                    # --------------------------------------------

                    for user_id, group in sub.groupby(
                        "LCLid",
                        sort=False,
                    ):

                        user_id = str(
                            user_id
                        )

                        stats = get_household_stats(
                            user_id
                        )

                        # ----------------------------------------
                        # Tariff cohort
                        # ----------------------------------------

                        cohort_values = (
                            group["stdorToU"]
                            .dropna()
                            .astype(str)
                            .str.strip()
                            .unique()
                        )

                        for cohort in cohort_values:

                            if cohort != "":
                                stats[
                                    "cohorts"
                                ].add(
                                    cohort
                                )

                        stats[
                            "rows_2013"
                        ] += len(
                            group
                        )

                        # ----------------------------------------
                        # Consumption-value checks
                        # ----------------------------------------

                        consumption = (
                            group[
                                "consumption_numeric"
                            ]
                            .to_numpy(
                                dtype=np.float64
                            )
                        )

                        finite_consumption = (
                            np.isfinite(
                                consumption
                            )
                        )

                        stats[
                            "nonfinite_consumption_rows"
                        ] += int(
                            np.sum(
                                ~finite_consumption
                            )
                        )

                        stats[
                            "negative_consumption_rows"
                        ] += int(
                            np.sum(
                                finite_consumption
                                & (consumption < 0)
                            )
                        )

                        # ----------------------------------------
                        # Timestamp checks
                        # ----------------------------------------

                        dt = (
                            group[
                                "parsed_datetime"
                            ]
                            .to_numpy(
                                dtype="datetime64[ns]"
                            )
                        )

                        valid_dt = (
                            ~np.isnat(dt)
                        )

                        stats[
                            "invalid_timestamp_rows"
                        ] += int(
                            np.sum(
                                ~valid_dt
                            )
                        )

                        if not valid_dt.any():
                            continue

                        dt_valid = dt[
                            valid_dt
                        ]

                        delta_ns = (
                            dt_valid
                            - YEAR_START
                        ).astype(
                            "timedelta64[ns]"
                        ).astype(
                            np.int64
                        )

                        # ----------------------------------------
                        # Check exact 30-minute alignment
                        # ----------------------------------------

                        on_grid = (
                            delta_ns
                            % HALF_HOUR_NS
                            == 0
                        )

                        stats[
                            "off_grid_timestamp_rows"
                        ] += int(
                            np.sum(
                                ~on_grid
                            )
                        )

                        if not on_grid.any():
                            continue

                        slot_numbers = (
                            delta_ns[
                                on_grid
                            ]
                            // HALF_HOUR_NS
                        )

                        # ----------------------------------------
                        # Check timestamp lies inside 2013
                        # ----------------------------------------

                        in_range = (
                            (slot_numbers >= 0)
                            &
                            (
                                slot_numbers
                                < EXPECTED_SLOTS
                            )
                        )

                        stats[
                            "out_of_range_timestamp_rows"
                        ] += int(
                            np.sum(
                                ~in_range
                            )
                        )

                        valid_slots = (
                            slot_numbers[
                                in_range
                            ]
                            .astype(
                                np.int64
                            )
                        )

                        if len(valid_slots) == 0:
                            continue

                        # ----------------------------------------
                        # Track first/last valid slot
                        # ----------------------------------------

                        current_min = int(
                            valid_slots.min()
                        )

                        current_max = int(
                            valid_slots.max()
                        )

                        if (
                            stats["min_slot"]
                            is None
                            or current_min
                            < stats["min_slot"]
                        ):

                            stats[
                                "min_slot"
                            ] = current_min

                        if (
                            stats["max_slot"]
                            is None
                            or current_max
                            > stats["max_slot"]
                        ):

                            stats[
                                "max_slot"
                            ] = current_max

                        # ----------------------------------------
                        # Detect duplicate timestamps
                        #
                        # First identify duplicates inside the
                        # current group/chunk.
                        # ----------------------------------------

                        unique_slots = np.unique(
                            valid_slots
                        )

                        duplicates_within_chunk = (
                            len(valid_slots)
                            - len(unique_slots)
                        )

                        # ----------------------------------------
                        # Convert current slots to packed bitset
                        # ----------------------------------------

                        current_bits = np.zeros(
                            BYTES_PER_USER,
                            dtype=np.uint8,
                        )

                        byte_indices = (
                            unique_slots // 8
                        )

                        bit_masks = (
                            1
                            << (
                                unique_slots % 8
                            )
                        ).astype(
                            np.uint8
                        )

                        np.bitwise_or.at(
                            current_bits,
                            byte_indices,
                            bit_masks,
                        )

                        # ----------------------------------------
                        # Existing household coverage
                        # ----------------------------------------

                        stored_bits = np.frombuffer(
                            stats[
                                "coverage_bits"
                            ],
                            dtype=np.uint8,
                        )

                        overlap_bits = (
                            stored_bits
                            & current_bits
                        )

                        duplicates_from_previous_chunks = int(
                            POPCOUNT[
                                overlap_bits
                            ].sum()
                        )

                        stats[
                            "duplicate_timestamp_rows"
                        ] += int(
                            duplicates_within_chunk
                            + duplicates_from_previous_chunks
                        )

                        # Add new coverage
                        np.bitwise_or(
                            stored_bits,
                            current_bits,
                            out=stored_bits,
                        )

            # --------------------------------------------
            # Progress reporting
            # --------------------------------------------

            if (
                file_number == 1
                or file_number % 10 == 0
                or file_number == len(csv_members)
            ):

                print(
                    f"Processed "
                    f"{file_number:3d}/"
                    f"{len(csv_members)} files"
                    f" | households seen: "
                    f"{len(household_stats):,}"
                    f" | 2013 rows: "
                    f"{total_2013_rows:,}"
                )

    # ------------------------------------------------------------
    # 6. Convert household audit to DataFrame
    # ------------------------------------------------------------

    audit_rows = []

    for user_id, stats in household_stats.items():

        bits = np.frombuffer(
            stats[
                "coverage_bits"
            ],
            dtype=np.uint8,
        )

        unique_slots = int(
            POPCOUNT[
                bits
            ].sum()
        )

        missing_slots = int(
            EXPECTED_SLOTS
            - unique_slots
        )

        cohorts = sorted(
            stats[
                "cohorts"
            ]
        )

        cohort_count = len(
            cohorts
        )

        cohort = (
            cohorts[0]
            if cohort_count == 1
            else "|".join(cohorts)
        )

        if stats["min_slot"] is None:

            first_timestamp = None
            last_timestamp = None

        else:

            first_timestamp = (
                pd.Timestamp(
                    YEAR_START
                )
                + pd.Timedelta(
                    minutes=30
                    * stats["min_slot"]
                )
            )

            last_timestamp = (
                pd.Timestamp(
                    YEAR_START
                )
                + pd.Timedelta(
                    minutes=30
                    * stats["max_slot"]
                )
            )

        # --------------------------------------------------------
        # Strict complete-year criterion
        # --------------------------------------------------------

        strict_complete = (

            cohort_count == 1

            and cohort in {
                "Std",
                "ToU",
            }

            and unique_slots
            == EXPECTED_SLOTS

            and stats[
                "duplicate_timestamp_rows"
            ] == 0

            and stats[
                "invalid_timestamp_rows"
            ] == 0

            and stats[
                "off_grid_timestamp_rows"
            ] == 0

            and stats[
                "out_of_range_timestamp_rows"
            ] == 0

            and stats[
                "nonfinite_consumption_rows"
            ] == 0

            and stats[
                "negative_consumption_rows"
            ] == 0
        )

        audit_rows.append(
            {

                "LCLid":
                    user_id,

                "cohort":
                    cohort,

                "cohort_count":
                    cohort_count,

                "rows_2013":
                    int(
                        stats[
                            "rows_2013"
                        ]
                    ),

                "unique_halfhour_slots":
                    unique_slots,

                "missing_halfhour_slots":
                    missing_slots,

                "coverage_percent":
                    (
                        100.0
                        * unique_slots
                        / EXPECTED_SLOTS
                    ),

                "duplicate_timestamp_rows":
                    int(
                        stats[
                            "duplicate_timestamp_rows"
                        ]
                    ),

                "invalid_timestamp_rows":
                    int(
                        stats[
                            "invalid_timestamp_rows"
                        ]
                    ),

                "off_grid_timestamp_rows":
                    int(
                        stats[
                            "off_grid_timestamp_rows"
                        ]
                    ),

                "out_of_range_timestamp_rows":
                    int(
                        stats[
                            "out_of_range_timestamp_rows"
                        ]
                    ),

                "nonfinite_consumption_rows":
                    int(
                        stats[
                            "nonfinite_consumption_rows"
                        ]
                    ),

                "negative_consumption_rows":
                    int(
                        stats[
                            "negative_consumption_rows"
                        ]
                    ),

                "first_valid_timestamp":
                    first_timestamp,

                "last_valid_timestamp":
                    last_timestamp,

                "strict_complete_2013":
                    bool(
                        strict_complete
                    ),
            }
        )

    audit_df = pd.DataFrame(
        audit_rows
    ).sort_values(
        "LCLid"
    ).reset_index(
        drop=True
    )

    # ------------------------------------------------------------
    # 7. Save detailed audit
    # ------------------------------------------------------------

    audit_df.to_csv(
        AUDIT_CSV_PATH,
        index=False,
    )

    # ------------------------------------------------------------
    # 8. Cohort-level summary
    # ------------------------------------------------------------

    cohort_summary = (
        audit_df.groupby(
            "cohort",
            dropna=False,
        )
        .agg(

            households=(
                "LCLid",
                "count",
            ),

            strict_complete_2013=(
                "strict_complete_2013",
                "sum",
            ),

            median_missing_slots=(
                "missing_halfhour_slots",
                "median",
            ),

            mean_coverage_percent=(
                "coverage_percent",
                "mean",
            ),
        )
        .reset_index()
    )

    # ------------------------------------------------------------
    # 9. Save machine-readable summary
    # ------------------------------------------------------------

    summary = {

        "archive":
            LCL_ZIP_PATH,

        "csv_files_scanned":
            int(
                len(csv_members)
            ),

        "total_rows_read":
            int(
                total_rows_read
            ),

        "total_2013_rows":
            int(
                total_2013_rows
            ),

        "households_with_2013_data":
            int(
                len(audit_df)
            ),

        "expected_halfhour_slots":
            int(
                EXPECTED_SLOTS
            ),

        "strict_complete_households_total":
            int(
                audit_df[
                    "strict_complete_2013"
                ].sum()
            ),

        "strict_complete_std":
            int(
                (
                    (
                        audit_df["cohort"]
                        == "Std"
                    )
                    &
                    audit_df[
                        "strict_complete_2013"
                    ]
                ).sum()
            ),

        "strict_complete_tou":
            int(
                (
                    (
                        audit_df["cohort"]
                        == "ToU"
                    )
                    &
                    audit_df[
                        "strict_complete_2013"
                    ]
                ).sum()
            ),

        "normalization_performed":
            False,

        "imputation_performed":
            False,

        "households_selected":
            False,

        "anp_profiles_created":
            False,
    }

    with open(
        AUDIT_JSON_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            summary,
            file,
            indent=2,
        )

    # ------------------------------------------------------------
    # 10. Final report
    # ------------------------------------------------------------

    print("\n" + "=" * 80)
    print("LCL 2013 AUDIT COMPLETE")
    print("=" * 80)

    print(
        "\nTotal raw rows scanned:",
        f"{total_rows_read:,}",
    )

    print(
        "2013 rows scanned:",
        f"{total_2013_rows:,}",
    )

    print(
        "Households with 2013 data:",
        f"{len(audit_df):,}",
    )

    print(
        "\nCohort summary:"
    )

    print(
        cohort_summary
    )

    print(
        "\nStrict complete 2013 households:"
    )

    print(
        "Std:",
        summary[
            "strict_complete_std"
        ],
    )

    print(
        "ToU:",
        summary[
            "strict_complete_tou"
        ],
    )

    print(
        "\nMissing-slot distribution:"
    )

    print(
        audit_df.groupby(
            "cohort"
        )[
            "missing_halfhour_slots"
        ]
        .describe()
    )

    print(
        "\nDetailed audit saved to:"
    )

    print(
        AUDIT_CSV_PATH
    )

    print(
        "\nSummary saved to:"
    )

    print(
        AUDIT_JSON_PATH
    )

    return audit_df


def audit_duplicate_consistency(RAW_ARCHIVE, REBUILT_ROOT, audit_df):
    LCL_ZIP_PATH = str(RAW_ARCHIVE)
    OUTPUT_DIR = Path(REBUILT_ROOT)

    # ============================================================
    # Duplicate consistency and zero-missing audit
    # ============================================================

    import zipfile

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Basic coverage counts from household completeness audit
    # ------------------------------------------------------------

    print("=" * 80)
    print("LCL 2013 DUPLICATE / COVERAGE DIAGNOSTIC")
    print("=" * 80)

    summary_rows = []

    for cohort in ["Std", "ToU"]:

        d = audit_df[
            audit_df["cohort"] == cohort
        ].copy()

        summary_rows.append(
            {
                "cohort": cohort,

                "households":
                    len(d),

                "missing_0":
                    int(
                        (
                            d["missing_halfhour_slots"] == 0
                        ).sum()
                    ),

                "missing_le_1":
                    int(
                        (
                            d["missing_halfhour_slots"] <= 1
                        ).sum()
                    ),

                "missing_le_2":
                    int(
                        (
                            d["missing_halfhour_slots"] <= 2
                        ).sum()
                    ),

                "missing_le_3":
                    int(
                        (
                            d["missing_halfhour_slots"] <= 3
                        ).sum()
                    ),

                "missing_le_4":
                    int(
                        (
                            d["missing_halfhour_slots"] <= 4
                        ).sum()
                    ),

                "missing_le_6":
                    int(
                        (
                            d["missing_halfhour_slots"] <= 6
                        ).sum()
                    ),

                "missing_le_10":
                    int(
                        (
                            d["missing_halfhour_slots"] <= 10
                        ).sum()
                    ),
            }
        )

    coverage_counts = pd.DataFrame(
        summary_rows
    )

    print(
        "\nCoverage counts before any selection:"
    )

    print(
        coverage_counts
    )

    # ------------------------------------------------------------
    # 2. Identify users worth checking for duplicate consistency
    #
    # All users with <= 10 missing slots are included because
    # these are the realistic candidates for our final dataset.
    # ------------------------------------------------------------

    candidate_ids = set(
        audit_df.loc[
            (
                audit_df["cohort"].isin(["Std", "ToU"])
            )
            &
            (
                audit_df["missing_halfhour_slots"] <= 10
            )
            &
            (
                audit_df["invalid_timestamp_rows"] == 0
            )
            &
            (
                audit_df["off_grid_timestamp_rows"] == 0
            )
            &
            (
                audit_df["nonfinite_consumption_rows"] == 0
            )
            &
            (
                audit_df["negative_consumption_rows"] == 0
            ),
            "LCLid",
        ].astype(str)
    )

    print(
        "\nCandidate households checked for duplicate consistency:",
        len(candidate_ids),
    )

    # ------------------------------------------------------------
    # 3. Scan raw archive again, retaining only candidate users
    #
    # For each (user, timestamp), determine whether duplicate
    # consumption values agree.
    # ------------------------------------------------------------

    duplicate_records = []

    USE_COLUMNS = [
        "LCLid",
        "stdorToU",
        "DateTime",
        "KWH/hh (per half hour) ",
    ]

    with zipfile.ZipFile(
        LCL_ZIP_PATH,
        "r",
    ) as zf:

        csv_members = sorted(
            [
                info.filename
                for info in zf.infolist()
                if (
                    not info.is_dir()
                    and info.filename.lower().endswith(".csv")
                )
            ]
        )

        retained_parts = []

        for file_number, csv_name in enumerate(
            csv_members,
            start=1,
        ):

            with zf.open(
                csv_name,
                "r",
            ) as file:

                for chunk in pd.read_csv(
                    file,
                    usecols=USE_COLUMNS,
                    chunksize=250_000,
                    low_memory=False,
                ):

                    chunk.columns = [
                        str(c).strip()
                        for c in chunk.columns
                    ]

                    # --------------------------------------------
                    # 2013 only
                    # --------------------------------------------

                    dt_text = (
                        chunk["DateTime"]
                        .astype("string")
                    )

                    mask = (
                        dt_text.str.startswith(
                            "2013-",
                            na=False,
                        )
                        &
                        chunk["LCLid"]
                        .astype(str)
                        .isin(candidate_ids)
                    )

                    if not mask.any():
                        continue

                    sub = chunk.loc[
                        mask,
                        [
                            "LCLid",
                            "DateTime",
                            "KWH/hh (per half hour)",
                        ],
                    ].copy()

                    sub["LCLid"] = (
                        sub["LCLid"]
                        .astype(str)
                    )

                    sub["DateTime"] = (
                        pd.to_datetime(
                            sub["DateTime"],
                            errors="coerce",
                        )
                    )

                    sub["value"] = (
                        pd.to_numeric(
                            sub[
                                "KWH/hh (per half hour)"
                            ],
                            errors="coerce",
                        )
                    )

                    retained_parts.append(
                        sub[
                            [
                                "LCLid",
                                "DateTime",
                                "value",
                            ]
                        ]
                    )

            if (
                file_number == 1
                or file_number % 20 == 0
                or file_number == len(csv_members)
            ):

                print(
                    f"Scanned {file_number:3d}/"
                    f"{len(csv_members)} files"
                )

    # ------------------------------------------------------------
    # 4. Combine candidate records
    # ------------------------------------------------------------

    candidate_data = pd.concat(
        retained_parts,
        ignore_index=True,
    )

    print(
        "\nCandidate rows retained:",
        f"{len(candidate_data):,}",
    )

    # ------------------------------------------------------------
    # 5. Examine duplicate (user, timestamp) groups
    # ------------------------------------------------------------

    duplicate_mask = candidate_data.duplicated(
        subset=[
            "LCLid",
            "DateTime",
        ],
        keep=False,
    )

    duplicates = candidate_data.loc[
        duplicate_mask
    ].copy()

    print(
        "Rows belonging to duplicate timestamp groups:",
        f"{len(duplicates):,}",
    )

    # ------------------------------------------------------------
    # 6. Determine whether duplicate values agree
    # ------------------------------------------------------------

    duplicate_group_audit = (
        duplicates
        .groupby(
            [
                "LCLid",
                "DateTime",
            ],
            sort=False,
        )
        .agg(
            n_rows=(
                "value",
                "size",
            ),
            n_unique_values=(
                "value",
                "nunique",
            ),
            min_value=(
                "value",
                "min",
            ),
            max_value=(
                "value",
                "max",
            ),
        )
        .reset_index()
    )

    duplicate_group_audit[
        "values_agree"
    ] = (
        duplicate_group_audit[
            "n_unique_values"
        ] == 1
    )

    print(
        "\nDuplicate timestamp groups:",
        f"{len(duplicate_group_audit):,}",
    )

    print(
        "Duplicate groups with identical values:",
        f"{duplicate_group_audit['values_agree'].sum():,}",
    )

    print(
        "Duplicate groups with conflicting values:",
        f"{(~duplicate_group_audit['values_agree']).sum():,}",
    )

    # ------------------------------------------------------------
    # 7. Household-level duplicate consistency
    # ------------------------------------------------------------

    duplicate_user_summary = (
        duplicate_group_audit
        .groupby(
            "LCLid"
        )
        .agg(

            duplicate_timestamp_groups=(
                "DateTime",
                "count",
            ),

            conflicting_duplicate_groups=(
                "values_agree",
                lambda x: int(
                    (~x).sum()
                ),
            ),
        )
        .reset_index()
    )

    # Households without duplicate groups get zero
    candidate_summary = (
        audit_df[
            audit_df["LCLid"]
            .astype(str)
            .isin(candidate_ids)
        ]
        .copy()
    )

    candidate_summary["LCLid"] = (
        candidate_summary["LCLid"]
        .astype(str)
    )

    candidate_summary = (
        candidate_summary
        .merge(
            duplicate_user_summary,
            on="LCLid",
            how="left",
        )
    )

    candidate_summary[
        [
            "duplicate_timestamp_groups",
            "conflicting_duplicate_groups",
        ]
    ] = (
        candidate_summary[
            [
                "duplicate_timestamp_groups",
                "conflicting_duplicate_groups",
            ]
        ]
        .fillna(0)
        .astype(int)
    )

    # ------------------------------------------------------------
    # 8. Clean-after-dedup criterion
    #
    # Note:
    # Duplicate timestamps are acceptable ONLY if all repeated
    # consumption values agree exactly.
    # ------------------------------------------------------------

    candidate_summary[
        "duplicates_consistent"
    ] = (
        candidate_summary[
            "conflicting_duplicate_groups"
        ] == 0
    )

    candidate_summary[
        "complete_after_safe_dedup"
    ] = (

        (
            candidate_summary[
                "missing_halfhour_slots"
            ] == 0
        )

        &
        candidate_summary[
            "duplicates_consistent"
        ]

        &
        (
            candidate_summary[
                "invalid_timestamp_rows"
            ] == 0
        )

        &
        (
            candidate_summary[
                "off_grid_timestamp_rows"
            ] == 0
        )

        &
        (
            candidate_summary[
                "nonfinite_consumption_rows"
            ] == 0
        )

        &
        (
            candidate_summary[
                "negative_consumption_rows"
            ] == 0
        )
    )

    # ------------------------------------------------------------
    # 9. Final cohort counts
    # ------------------------------------------------------------

    final_diagnostic = (
        candidate_summary
        .groupby(
            "cohort"
        )
        .agg(

            candidate_households=(
                "LCLid",
                "count",
            ),

            zero_missing=(
                "missing_halfhour_slots",
                lambda x: int(
                    (x == 0).sum()
                ),
            ),

            consistent_duplicates=(
                "duplicates_consistent",
                "sum",
            ),

            complete_after_safe_dedup=(
                "complete_after_safe_dedup",
                "sum",
            ),

            households_with_conflicting_duplicates=(
                "conflicting_duplicate_groups",
                lambda x: int(
                    (x > 0).sum()
                ),
            ),
        )
        .reset_index()
    )

    print(
        "\n" + "=" * 80
    )

    print(
        "FINAL DUPLICATE / COVERAGE DIAGNOSTIC"
    )

    print(
        "=" * 80
    )

    print(
        final_diagnostic
    )

    # ------------------------------------------------------------
    # 10. Show examples of conflicting duplicate values, if any
    # ------------------------------------------------------------

    conflicts = duplicate_group_audit[
        ~duplicate_group_audit[
            "values_agree"
        ]
    ]

    if len(conflicts) > 0:

        print(
            "\nExample conflicting duplicate groups:"
        )

        print(
            conflicts.head(20)
        )

    else:

        print(
            "\nNo conflicting duplicate consumption "
            "values were found among candidate households."
        )

    # ------------------------------------------------------------
    # 11. Save diagnostic
    # ------------------------------------------------------------

    DUPLICATE_AUDIT_PATH = (
        OUTPUT_DIR
        / "lcl_2013_duplicate_consistency_audit.csv"
    )

    candidate_summary.to_csv(
        DUPLICATE_AUDIT_PATH,
        index=False,
    )

    print(
        "\nDiagnostic saved to:"
    )

    print(
        DUPLICATE_AUDIT_PATH
    )

    return candidate_summary


def select_households(REBUILT_ROOT, candidate_summary):
    # ============================================================
    # Select 400 users independently for
    #                LCL-Std and LCL-dToU
    # ============================================================

    from pathlib import Path
    import json

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Fixed configuration
    # ------------------------------------------------------------

    SELECTION_SEED = 42

    MAX_MISSING_SLOTS = 1

    N_USERS_STD = 400
    N_USERS_DTOU = 400

    EXPECTED_SLOTS = 17_520

    OUTPUT_ROOT = Path(
        str(REBUILT_ROOT)
    )

    SELECTION_DIR = (
        OUTPUT_ROOT
        / "selected_users"
    )

    SELECTION_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    STD_USERS_PATH = (
        SELECTION_DIR
        / "LCL_Std_selected_400_users_seed42.csv"
    )

    DTOU_USERS_PATH = (
        SELECTION_DIR
        / "LCL_dToU_selected_400_users_seed42.csv"
    )

    SUMMARY_PATH = (
        SELECTION_DIR
        / "LCL_Std_dToU_selection_summary.json"
    )

    # ------------------------------------------------------------
    # 2. Check duplicate-consistency audit are available
    # ------------------------------------------------------------

    required_columns = [
        "LCLid",
        "cohort",
        "missing_halfhour_slots",
        "duplicates_consistent",
        "invalid_timestamp_rows",
        "off_grid_timestamp_rows",
        "out_of_range_timestamp_rows",
        "nonfinite_consumption_rows",
        "negative_consumption_rows",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in candidate_summary.columns
    ]

    if missing_columns:

        raise RuntimeError(
            "candidate_summary is missing required columns: "
            f"{missing_columns}"
        )

    # ------------------------------------------------------------
    # 3. Common fixed eligibility rule
    # ------------------------------------------------------------

    eligible_mask = (

        candidate_summary[
            "cohort"
        ].isin(
            [
                "Std",
                "ToU",
            ]
        )

        &
        candidate_summary[
            "duplicates_consistent"
        ]

        &
        (
            candidate_summary[
                "missing_halfhour_slots"
            ]
            <= MAX_MISSING_SLOTS
        )

        &
        (
            candidate_summary[
                "invalid_timestamp_rows"
            ]
            == 0
        )

        &
        (
            candidate_summary[
                "off_grid_timestamp_rows"
            ]
            == 0
        )

        &
        (
            candidate_summary[
                "out_of_range_timestamp_rows"
            ]
            == 0
        )

        &
        (
            candidate_summary[
                "nonfinite_consumption_rows"
            ]
            == 0
        )

        &
        (
            candidate_summary[
                "negative_consumption_rows"
            ]
            == 0
        )
    )

    eligible_df = (
        candidate_summary.loc[
            eligible_mask
        ]
        .copy()
    )

    # ------------------------------------------------------------
    # 4. Create two completely independent eligible pools
    # ------------------------------------------------------------

    eligible_std = (
        eligible_df[
            eligible_df["cohort"] == "Std"
        ]
        .copy()
        .sort_values("LCLid")
        .reset_index(drop=True)
    )

    eligible_dtou = (
        eligible_df[
            eligible_df["cohort"] == "ToU"
        ]
        .copy()
        .sort_values("LCLid")
        .reset_index(drop=True)
    )

    print("=" * 80)
    print("LCL INDEPENDENT COHORT SELECTION")
    print("=" * 80)

    print(
        "\nLCL-Std eligible households:",
        len(eligible_std),
    )

    print(
        "LCL-dToU eligible households:",
        len(eligible_dtou),
    )

    assert len(eligible_std) == 1821, (
        f"Expected 1821 eligible Std users, "
        f"got {len(eligible_std)}"
    )

    assert len(eligible_dtou) == 478, (
        f"Expected 478 eligible dToU users, "
        f"got {len(eligible_dtou)}"
    )

    # ------------------------------------------------------------
    # 5. Select LCL-Std users independently
    # ------------------------------------------------------------

    rng_std = np.random.default_rng(
        SELECTION_SEED
    )

    std_selected_indices = rng_std.choice(
        len(eligible_std),
        size=N_USERS_STD,
        replace=False,
    )

    selected_std = (
        eligible_std.iloc[
            std_selected_indices
        ]
        .copy()
        .sort_values("LCLid")
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------
    # 6. Select LCL-dToU users independently
    # ------------------------------------------------------------

    rng_dtou = np.random.default_rng(
        SELECTION_SEED
    )

    dtou_selected_indices = rng_dtou.choice(
        len(eligible_dtou),
        size=N_USERS_DTOU,
        replace=False,
    )

    selected_dtou = (
        eligible_dtou.iloc[
            dtou_selected_indices
        ]
        .copy()
        .sort_values("LCLid")
        .reset_index(drop=True)
    )

    # ------------------------------------------------------------
    # 7. Add permanent selection ranks
    # ------------------------------------------------------------

    selected_std.insert(
        0,
        "selection_rank",
        np.arange(
            1,
            N_USERS_STD + 1,
        ),
    )

    selected_dtou.insert(
        0,
        "selection_rank",
        np.arange(
            1,
            N_USERS_DTOU + 1,
        ),
    )

    # ------------------------------------------------------------
    # 8. Sanity checks
    # ------------------------------------------------------------

    assert len(selected_std) == 400
    assert len(selected_dtou) == 400

    assert selected_std["LCLid"].is_unique
    assert selected_dtou["LCLid"].is_unique

    # Cohorts must remain distinct
    assert (
        selected_std["cohort"]
        == "Std"
    ).all()

    assert (
        selected_dtou["cohort"]
        == "ToU"
    ).all()

    # No household may appear in both datasets
    assert set(
        selected_std["LCLid"]
    ).isdisjoint(
        set(
            selected_dtou["LCLid"]
        )
    )

    # Fixed missingness rule
    assert (
        selected_std[
            "missing_halfhour_slots"
        ]
        <= 1
    ).all()

    assert (
        selected_dtou[
            "missing_halfhour_slots"
        ]
        <= 1
    ).all()

    # ------------------------------------------------------------
    # 9. Save independent selected-user lists
    # ------------------------------------------------------------

    selected_std.to_csv(
        STD_USERS_PATH,
        index=False,
    )

    selected_dtou.to_csv(
        DTOU_USERS_PATH,
        index=False,
    )

    # ------------------------------------------------------------
    # 10. Summarise selected cohorts
    # ------------------------------------------------------------

    std_zero_missing = int(
        (
            selected_std[
                "missing_halfhour_slots"
            ] == 0
        ).sum()
    )

    std_one_missing = int(
        (
            selected_std[
                "missing_halfhour_slots"
            ] == 1
        ).sum()
    )

    dtou_zero_missing = int(
        (
            selected_dtou[
                "missing_halfhour_slots"
            ] == 0
        ).sum()
    )

    dtou_one_missing = int(
        (
            selected_dtou[
                "missing_halfhour_slots"
            ] == 1
        ).sum()
    )

    selection_summary = {

        "selection_seed":
            SELECTION_SEED,

        "eligibility_max_missing_slots":
            MAX_MISSING_SLOTS,

        "expected_2013_halfhour_slots":
            EXPECTED_SLOTS,

        "maximum_missing_percentage":
            (
                100.0
                * MAX_MISSING_SLOTS
                / EXPECTED_SLOTS
            ),

        "LCL_Std": {

            "eligible_households":
                len(eligible_std),

            "selected_households":
                len(selected_std),

            "selected_zero_missing":
                std_zero_missing,

            "selected_one_missing":
                std_one_missing,
        },

        "LCL_dToU": {

            "eligible_households":
                len(eligible_dtou),

            "selected_households":
                len(selected_dtou),

            "selected_zero_missing":
                dtou_zero_missing,

            "selected_one_missing":
                dtou_one_missing,
        },

        "cohorts_processed_independently":
            True,

        "duplicates_removed":
            False,

        "missing_values_imputed":
            False,

        "normalization_performed":
            False,

        "anp_profiles_created":
            False,
    }

    with open(
        SUMMARY_PATH,
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            selection_summary,
            file,
            indent=2,
        )

    # ------------------------------------------------------------
    # 11. Final report
    # ------------------------------------------------------------

    print("\n" + "-" * 80)

    print("LCL-Std")

    print(
        "Eligible pool:",
        len(eligible_std),
    )

    print(
        "Selected:",
        len(selected_std),
    )

    print(
        "Zero missing:",
        std_zero_missing,
    )

    print(
        "One missing:",
        std_one_missing,
    )

    print("\n" + "-" * 80)

    print("LCL-dToU")

    print(
        "Eligible pool:",
        len(eligible_dtou),
    )

    print(
        "Selected:",
        len(selected_dtou),
    )

    print(
        "Zero missing:",
        dtou_zero_missing,
    )

    print(
        "One missing:",
        dtou_one_missing,
    )

    print("\n" + "-" * 80)

    print(
        "Overlap between selected cohorts:",
        len(
            set(
                selected_std["LCLid"]
            )
            &
            set(
                selected_dtou["LCLid"]
            )
        ),
    )

    print(
        "\nLCL-Std user list saved:"
    )

    print(
        STD_USERS_PATH
    )

    print(
        "\nLCL-dToU user list saved:"
    )

    print(
        DTOU_USERS_PATH
    )

    print(
        "\nSelection summary saved:"
    )

    print(
        SUMMARY_PATH
    )

    print("\n" + "=" * 80)
    print("TWO INDEPENDENT USER SETS FROZEN")
    print("=" * 80)


def build_std_matrix(RAW_ARCHIVE, REBUILT_ROOT):
    # ============================================================
    # Construct raw LCL-Std matrix
    #                NO interpolation yet
    # ============================================================

    from pathlib import Path
    import zipfile

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Paths and configuration
    # ------------------------------------------------------------

    ZIP_PATH = Path(
        str(RAW_ARCHIVE)
    )

    SELECTED_STD_PATH = Path(
        str(REBUILT_ROOT / 'selected_users/LCL_Std_selected_400_users_seed42.csv')
    )

    MATRIX_DIR = Path(
        str(REBUILT_ROOT / 'matrices')
    )

    MATRIX_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RAW_STD_MATRIX_PATH = (
        MATRIX_DIR
        / "LCL_matrix_2013_400users_Std_preimputation.csv"
    )

    STD_MISSING_REPORT_PATH = (
        MATRIX_DIR
        / "LCL_Std_selected_400_missing_timestamp_report.csv"
    )

    EXPECTED_SLOTS = 17_520

    START_2013 = pd.Timestamp(
        "2013-01-01 00:00:00"
    )

    END_2013 = pd.Timestamp(
        "2013-12-31 23:30:00"
    )

    FULL_GRID = pd.date_range(
        start=START_2013,
        end=END_2013,
        freq="30min",
    )

    assert len(FULL_GRID) == EXPECTED_SLOTS

    # Raw LCL column names
    COL_ID = "LCLid"
    COL_COHORT = "stdorToU"
    COL_TIME = "DateTime"
    COL_KWH = "KWH/hh (per half hour) "

    # ------------------------------------------------------------
    # 2. Load fixed LCL-Std user list
    # ------------------------------------------------------------

    selected_std = pd.read_csv(
        SELECTED_STD_PATH
    )

    assert len(selected_std) == 400
    assert selected_std["LCLid"].is_unique
    assert (selected_std["cohort"] == "Std").all()
    assert (
        selected_std["missing_halfhour_slots"]
        <= 1
    ).all()

    # Deterministic household-column order
    selected_std = (
        selected_std
        .sort_values("LCLid")
        .reset_index(drop=True)
    )

    std_ids = (
        selected_std["LCLid"]
        .astype(str)
        .tolist()
    )

    std_id_set = set(std_ids)

    user_to_col = {
        uid: i
        for i, uid in enumerate(std_ids)
    }

    # ------------------------------------------------------------
    # 3. Allocate raw matrix
    # ------------------------------------------------------------

    # float64 is used here to avoid changing the parsed raw values.
    std_matrix = np.full(
        (
            EXPECTED_SLOTS,
            len(std_ids),
        ),
        np.nan,
        dtype=np.float64,
    )

    # ------------------------------------------------------------
    # 4. Audit counters
    # ------------------------------------------------------------

    selected_rows_2013 = 0

    duplicate_rows_removed = 0
    conflicting_duplicate_rows = 0

    wrong_cohort_rows = 0
    invalid_timestamp_rows = 0
    off_grid_rows = 0
    out_of_range_rows = 0
    nonfinite_rows = 0
    negative_rows = 0

    # ------------------------------------------------------------
    # 5. Scan all raw LCL files
    # ------------------------------------------------------------

    print("=" * 80)
    print("BUILDING RAW LCL-STD 2013 MATRIX")
    print("=" * 80)

    print(
        "\nSelected households:",
        len(std_ids),
    )

    print(
        "Expected half-hour slots:",
        EXPECTED_SLOTS,
    )

    with zipfile.ZipFile(
        ZIP_PATH,
        "r",
    ) as zf:

        csv_members = [
            name
            for name in zf.namelist()
            if name.lower().endswith(".csv")
        ]

        print(
            "CSV files to scan:",
            len(csv_members),
        )

        for file_idx, member in enumerate(
            csv_members,
            start=1,
        ):

            with zf.open(member) as file_obj:

                reader = pd.read_csv(
                    file_obj,
                    usecols=[
                        COL_ID,
                        COL_COHORT,
                        COL_TIME,
                        COL_KWH,
                    ],
                    chunksize=250_000,
                    low_memory=False,
                )

                for chunk in reader:

                    # --------------------------------------------
                    # Selected LCL-Std households only
                    # --------------------------------------------

                    chunk[COL_ID] = (
                        chunk[COL_ID]
                        .astype(str)
                    )

                    chunk = chunk[
                        chunk[COL_ID].isin(
                            std_id_set
                        )
                    ].copy()

                    if len(chunk) == 0:
                        continue

                    # --------------------------------------------
                    # 2013 only
                    # --------------------------------------------

                    time_as_text = (
                        chunk[COL_TIME]
                        .astype(str)
                    )

                    chunk = chunk[
                        time_as_text.str.startswith(
                            "2013-"
                        )
                    ].copy()

                    if len(chunk) == 0:
                        continue

                    selected_rows_2013 += len(chunk)

                    # --------------------------------------------
                    # Verify cohort
                    # --------------------------------------------

                    wrong_cohort = (
                        chunk[COL_COHORT]
                        .astype(str)
                        .str.strip()
                        != "Std"
                    )

                    wrong_cohort_rows += int(
                        wrong_cohort.sum()
                    )

                    # --------------------------------------------
                    # Parse timestamp and consumption
                    # --------------------------------------------

                    dt = pd.to_datetime(
                        chunk[COL_TIME],
                        errors="coerce",
                    )

                    values = pd.to_numeric(
                        chunk[COL_KWH],
                        errors="coerce",
                    )

                    # Invalid timestamps
                    invalid_ts = dt.isna()

                    invalid_timestamp_rows += int(
                        invalid_ts.sum()
                    )

                    # Non-finite consumption
                    values_np = values.to_numpy(
                        dtype=np.float64
                    )

                    nonfinite = ~np.isfinite(
                        values_np
                    )

                    nonfinite_rows += int(
                        nonfinite.sum()
                    )

                    # Negative consumption
                    negative = (
                        np.isfinite(values_np)
                        &
                        (values_np < 0)
                    )

                    negative_rows += int(
                        negative.sum()
                    )

                    # --------------------------------------------
                    # Convert timestamp to half-hour slot
                    # --------------------------------------------

                    delta_seconds = (
                        dt - START_2013
                    ).dt.total_seconds()

                    slot_float = (
                        delta_seconds
                        / 1800.0
                    )

                    # Exact half-hour alignment
                    finite_slot = np.isfinite(
                        slot_float.to_numpy()
                    )

                    rounded_slot = np.rint(
                        slot_float.fillna(-1)
                    ).astype(np.int64)

                    off_grid = (
                        finite_slot
                        &
                        (
                            np.abs(
                                slot_float.to_numpy()
                                -
                                rounded_slot.to_numpy()
                            )
                            > 1e-9
                        )
                    )

                    off_grid_rows += int(
                        off_grid.sum()
                    )

                    out_of_range = (
                        finite_slot
                        &
                        (
                            (
                                rounded_slot.to_numpy()
                                < 0
                            )
                            |
                            (
                                rounded_slot.to_numpy()
                                >= EXPECTED_SLOTS
                            )
                        )
                    )

                    out_of_range_rows += int(
                        out_of_range.sum()
                    )

                    # --------------------------------------------
                    # Valid rows expected from household completeness audit
                    # --------------------------------------------

                    valid = (
                        (~wrong_cohort.to_numpy())
                        &
                        (~invalid_ts.to_numpy())
                        &
                        (~nonfinite)
                        &
                        (~negative)
                        &
                        (~off_grid)
                        &
                        (~out_of_range)
                    )

                    if not valid.any():
                        continue

                    temp = pd.DataFrame(
                        {
                            "LCLid":
                                chunk.loc[
                                    valid,
                                    COL_ID,
                                ].astype(str).to_numpy(),

                            "slot":
                                rounded_slot.loc[
                                    valid
                                ].to_numpy(
                                    dtype=np.int64
                                ),

                            "kwh":
                                values_np[
                                    valid
                                ],
                        }
                    )

                    # --------------------------------------------
                    # Handle duplicates occurring within chunk
                    # --------------------------------------------

                    dup_mask = temp.duplicated(
                        subset=[
                            "LCLid",
                            "slot",
                        ],
                        keep=False,
                    )

                    if dup_mask.any():

                        dup_groups = (
                            temp.loc[
                                dup_mask
                            ]
                            .groupby(
                                [
                                    "LCLid",
                                    "slot",
                                ],
                                sort=False,
                            )["kwh"]
                        )

                        conflicting_groups = (
                            dup_groups.nunique()
                            > 1
                        )

                        if conflicting_groups.any():

                            conflicting_duplicate_rows += int(
                                conflicting_groups.sum()
                            )

                    before_dedup = len(temp)

                    temp = temp.drop_duplicates(
                        subset=[
                            "LCLid",
                            "slot",
                            "kwh",
                        ],
                        keep="first",
                    )

                    duplicate_rows_removed += (
                        before_dedup
                        - len(temp)
                    )

                    # --------------------------------------------
                    # Insert into matrix and detect duplicates
                    # across chunks/files
                    # --------------------------------------------

                    for uid, user_rows in temp.groupby(
                        "LCLid",
                        sort=False,
                    ):

                        col_idx = user_to_col[
                            uid
                        ]

                        slots = user_rows[
                            "slot"
                        ].to_numpy(
                            dtype=np.int64
                        )

                        vals = user_rows[
                            "kwh"
                        ].to_numpy(
                            dtype=np.float64
                        )

                        existing = std_matrix[
                            slots,
                            col_idx,
                        ]

                        already_seen = ~np.isnan(
                            existing
                        )

                        if already_seen.any():

                            duplicate_rows_removed += int(
                                already_seen.sum()
                            )

                            conflicts = (
                                existing[
                                    already_seen
                                ]
                                !=
                                vals[
                                    already_seen
                                ]
                            )

                            conflicting_duplicate_rows += int(
                                conflicts.sum()
                            )

                        new_rows = ~already_seen

                        std_matrix[
                            slots[new_rows],
                            col_idx,
                        ] = vals[
                            new_rows
                        ]

            if (
                file_idx == 1
                or file_idx % 20 == 0
                or file_idx == len(csv_members)
            ):

                print(
                    f"Scanned "
                    f"{file_idx:>3}/{len(csv_members)} files"
                )

    # ------------------------------------------------------------
    # 6. Hard quality assertions
    # ------------------------------------------------------------

    print("\n" + "-" * 80)
    print("RAW DATA QUALITY CHECKS")
    print("-" * 80)

    print(
        "Selected 2013 rows scanned:",
        f"{selected_rows_2013:,}",
    )

    print(
        "Duplicate rows collapsed:",
        f"{duplicate_rows_removed:,}",
    )

    print(
        "Conflicting duplicate rows:",
        conflicting_duplicate_rows,
    )

    print(
        "Wrong-cohort rows:",
        wrong_cohort_rows,
    )

    print(
        "Invalid timestamp rows:",
        invalid_timestamp_rows,
    )

    print(
        "Off-grid rows:",
        off_grid_rows,
    )

    print(
        "Out-of-range rows:",
        out_of_range_rows,
    )

    print(
        "Non-finite consumption rows:",
        nonfinite_rows,
    )

    print(
        "Negative consumption rows:",
        negative_rows,
    )

    assert conflicting_duplicate_rows == 0
    assert wrong_cohort_rows == 0
    assert invalid_timestamp_rows == 0
    assert off_grid_rows == 0
    assert out_of_range_rows == 0
    assert nonfinite_rows == 0
    assert negative_rows == 0

    # ------------------------------------------------------------
    # 7. Check missingness against fixed audit
    # ------------------------------------------------------------

    observed_missing_per_user = (
        np.isnan(std_matrix)
        .sum(axis=0)
    )

    expected_missing_per_user = (
        selected_std[
            "missing_halfhour_slots"
        ]
        .to_numpy(
            dtype=np.int64
        )
    )

    assert np.array_equal(
        observed_missing_per_user,
        expected_missing_per_user,
    ), (
        "Observed missingness does not match "
        "the fixed household completeness audit."
    )

    zero_missing = int(
        (
            observed_missing_per_user
            == 0
        ).sum()
    )

    one_missing = int(
        (
            observed_missing_per_user
            == 1
        ).sum()
    )

    print("\n" + "-" * 80)
    print("SELECTED-HOUSEHOLD COVERAGE")
    print("-" * 80)

    print(
        "Households with zero missing:",
        zero_missing,
    )

    print(
        "Households with one missing:",
        one_missing,
    )

    print(
        "Households with >1 missing:",
        int(
            (
                observed_missing_per_user
                > 1
            ).sum()
        ),
    )

    print(
        "Total missing matrix cells:",
        int(
            np.isnan(std_matrix).sum()
        ),
    )

    assert zero_missing == 189
    assert one_missing == 211

    assert (
        observed_missing_per_user
        <= 1
    ).all()

    # ------------------------------------------------------------
    # 8. Create exact missing-timestamp report
    # ------------------------------------------------------------

    missing_records = []

    missing_row_indices, missing_col_indices = (
        np.where(
            np.isnan(std_matrix)
        )
    )

    for row_idx, col_idx in zip(
        missing_row_indices,
        missing_col_indices,
    ):

        missing_records.append(
            {
                "LCLid":
                    std_ids[col_idx],

                "timestamp":
                    FULL_GRID[row_idx],

                "slot":
                    int(row_idx),

                "is_first_slot":
                    bool(row_idx == 0),

                "is_last_slot":
                    bool(
                        row_idx
                        == EXPECTED_SLOTS - 1
                    ),
            }
        )

    missing_report = pd.DataFrame(
        missing_records
    )

    assert len(missing_report) == 211

    if len(missing_report) > 0:

        boundary_missing = (
            missing_report[
                "is_first_slot"
            ]
            |
            missing_report[
                "is_last_slot"
            ]
        )

        print(
            "\nMissing values at first/last "
            "annual timestamp:",
            int(
                boundary_missing.sum()
            ),
        )

        print(
            "\nFirst 10 missing observations:"
        )

        print(
            missing_report.head(10)
        )

    # ------------------------------------------------------------
    # 9. Save raw pre-imputation matrix
    # ------------------------------------------------------------

    std_matrix_df = pd.DataFrame(
        std_matrix,
        index=FULL_GRID,
        columns=std_ids,
    )

    std_matrix_df.index.name = "timestamp"

    std_matrix_df.to_csv(
        RAW_STD_MATRIX_PATH
    )

    missing_report.to_csv(
        STD_MISSING_REPORT_PATH,
        index=False,
    )

    # ------------------------------------------------------------
    # 10. Final state
    # ------------------------------------------------------------

    print("\n" + "=" * 80)
    print("RAW LCL-STD MATRIX CONSTRUCTED")
    print("=" * 80)

    print(
        "\nMatrix shape:",
        std_matrix_df.shape,
    )

    print(
        "Expected shape:",
        (17_520, 400),
    )

    print(
        "Remaining NaNs:",
        int(
            std_matrix_df.isna()
            .sum()
            .sum()
        ),
    )

    print(
        "\nRaw matrix saved to:"
    )

    print(
        RAW_STD_MATRIX_PATH
    )

    print(
        "\nMissing-timestamp report saved to:"
    )

    print(
        STD_MISSING_REPORT_PATH
    )

    print(
        "Exact duplicates collapsed:",
        True,
    )


def impute_std_matrix(REBUILT_ROOT):
    # ============================================================
    # Finalize LCL-Std
    #                causal one-step forward fill
    # ============================================================

    from pathlib import Path

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Paths
    # ------------------------------------------------------------

    MATRIX_DIR = Path(
        str(REBUILT_ROOT / 'matrices')
    )

    STD_PRE_PATH = (
        MATRIX_DIR
        / "LCL_matrix_2013_400users_Std_preimputation.csv"
    )

    STD_MISSING_REPORT_PATH = (
        MATRIX_DIR
        / "LCL_Std_selected_400_missing_timestamp_report.csv"
    )

    STD_FINAL_PATH = (
        MATRIX_DIR
        / "LCL_matrix_2013_400users_Std.csv"
    )

    STD_IMPUTATION_LOG_PATH = (
        MATRIX_DIR
        / "LCL_Std_imputation_log.csv"
    )

    # ------------------------------------------------------------
    # 2. Load raw matrix
    # ------------------------------------------------------------

    std_raw = pd.read_csv(
        STD_PRE_PATH,
        index_col="timestamp",
        parse_dates=["timestamp"],
    )

    std_raw.index.name = "timestamp"

    print("=" * 80)
    print("FINALIZING LCL-STD")
    print("=" * 80)

    print(
        "\nRaw matrix shape:",
        std_raw.shape,
    )

    print(
        "Raw missing cells:",
        int(std_raw.isna().sum().sum()),
    )

    assert std_raw.shape == (17_520, 400)

    assert int(
        std_raw.isna().sum().sum()
    ) == 211

    # ------------------------------------------------------------
    # 3. Preserve raw matrix for verification
    # ------------------------------------------------------------

    std_final = std_raw.copy()

    # ------------------------------------------------------------
    # 4. Load fixed missing report
    # ------------------------------------------------------------

    missing_report = pd.read_csv(
        STD_MISSING_REPORT_PATH,
        parse_dates=["timestamp"],
    )

    assert len(missing_report) == 211

    # ------------------------------------------------------------
    # 5. Causal one-step forward fill
    # ------------------------------------------------------------

    imputation_records = []

    for row in missing_report.itertuples(
        index=False
    ):

        uid = str(row.LCLid)

        timestamp = pd.Timestamp(
            row.timestamp
        )

        slot = int(row.slot)

        # Missing value must exist in raw matrix
        assert pd.isna(
            std_final.loc[
                timestamp,
                uid,
            ]
        )

        # No boundary missing values were found
        assert slot > 0

        previous_timestamp = (
            std_final.index[
                slot - 1
            ]
        )

        previous_value = std_final.iloc[
            slot - 1
        ][uid]

        # Previous observation must be available
        assert pd.notna(
            previous_value
        )

        # Optional next value retained for audit only.
        # It is NOT used for imputation.
        next_timestamp = (
            std_final.index[
                slot + 1
            ]
        )

        next_value = std_final.iloc[
            slot + 1
        ][uid]

        assert pd.notna(
            next_value
        )

        # Causal imputation
        std_final.loc[
            timestamp,
            uid,
        ] = previous_value

        imputation_records.append(
            {
                "LCLid":
                    uid,

                "missing_timestamp":
                    timestamp,

                "previous_timestamp":
                    previous_timestamp,

                "imputed_value":
                    float(previous_value),

                "next_timestamp":
                    next_timestamp,

                "next_observed_value":
                    float(next_value),

                "method":
                    "previous_halfhour_forward_fill",
            }
        )

    imputation_log = pd.DataFrame(
        imputation_records
    )

    # ------------------------------------------------------------
    # 6. Verify complete matrix
    # ------------------------------------------------------------

    remaining_nan = int(
        std_final.isna()
        .sum()
        .sum()
    )

    print(
        "\nRemaining NaNs:",
        remaining_nan,
    )

    assert remaining_nan == 0

    # ------------------------------------------------------------
    # 7. Verify ONLY originally missing cells changed
    # ------------------------------------------------------------

    raw_values = std_raw.to_numpy(
        dtype=np.float64
    )

    final_values = std_final.to_numpy(
        dtype=np.float64
    )

    originally_observed = ~np.isnan(
        raw_values
    )

    observed_values_changed = int(
        np.sum(
            raw_values[
                originally_observed
            ]
            !=
            final_values[
                originally_observed
            ]
        )
    )

    print(
        "Originally observed cells changed:",
        observed_values_changed,
    )

    assert observed_values_changed == 0

    # Number of imputed values
    imputed_count = int(
        np.sum(
            np.isnan(raw_values)
            &
            np.isfinite(final_values)
        )
    )

    print(
        "Cells imputed:",
        imputed_count,
    )

    assert imputed_count == 211

    # ------------------------------------------------------------
    # 8. Final quality checks
    # ------------------------------------------------------------

    assert np.isfinite(
        final_values
    ).all()

    assert (
        final_values >= 0
    ).all()

    assert std_final.index.is_unique

    assert std_final.columns.is_unique

    assert std_final.index.is_monotonic_increasing

    expected_grid = pd.date_range(
        "2013-01-01 00:00:00",
        "2013-12-31 23:30:00",
        freq="30min",
    )

    assert std_final.index.equals(
        expected_grid
    )

    # ------------------------------------------------------------
    # 9. Save final LCL-Std matrix
    # ------------------------------------------------------------

    std_final.to_csv(
        STD_FINAL_PATH
    )

    imputation_log.to_csv(
        STD_IMPUTATION_LOG_PATH,
        index=False,
    )

    # ------------------------------------------------------------
    # 10. Final report
    # ------------------------------------------------------------

    total_cells = (
        std_final.shape[0]
        *
        std_final.shape[1]
    )

    imputation_percentage = (
        100.0
        * imputed_count
        / total_cells
    )

    print("\n" + "=" * 80)
    print("FINAL LCL-STD MATRIX COMPLETE")
    print("=" * 80)

    print(
        "\nFinal shape:",
        std_final.shape,
    )

    print(
        "Expected shape:",
        (17_520, 400),
    )

    print(
        "Remaining NaNs:",
        remaining_nan,
    )

    print(
        "Imputed cells:",
        imputed_count,
    )

    print(
        "Imputed fraction:",
        f"{imputation_percentage:.6f}%",
    )

    print(
        "Observed cells modified:",
        observed_values_changed,
    )

    print(
        "\nFinal matrix saved to:"
    )

    print(
        STD_FINAL_PATH
    )

    print(
        "\nImputation audit log saved to:"
    )

    print(
        STD_IMPUTATION_LOG_PATH
    )


def build_dtou_matrix(RAW_ARCHIVE, REBUILT_ROOT):
    # ============================================================
    # Construct raw LCL-dToU matrix
    #                NO interpolation
    # ============================================================

    from pathlib import Path
    import zipfile

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Paths and configuration
    # ------------------------------------------------------------

    ZIP_PATH = Path(
        str(RAW_ARCHIVE)
    )

    SELECTED_DTOU_PATH = Path(
        str(REBUILT_ROOT / 'selected_users/LCL_dToU_selected_400_users_seed42.csv')
    )

    MATRIX_DIR = Path(
        str(REBUILT_ROOT / 'matrices')
    )

    MATRIX_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    RAW_DTOU_MATRIX_PATH = (
        MATRIX_DIR
        / "LCL_matrix_2013_400users_dToU_preimputation.csv"
    )

    DTOU_MISSING_REPORT_PATH = (
        MATRIX_DIR
        / "LCL_dToU_selected_400_missing_timestamp_report.csv"
    )

    EXPECTED_SLOTS = 17_520

    START_2013 = pd.Timestamp("2013-01-01 00:00:00")
    END_2013 = pd.Timestamp("2013-12-31 23:30:00")

    FULL_GRID = pd.date_range(
        START_2013,
        END_2013,
        freq="30min",
    )

    assert len(FULL_GRID) == EXPECTED_SLOTS

    COL_ID = "LCLid"
    COL_COHORT = "stdorToU"
    COL_TIME = "DateTime"
    COL_KWH = "KWH/hh (per half hour) "

    # ------------------------------------------------------------
    # 2. Load fixed LCL-dToU user list
    # ------------------------------------------------------------

    selected_dtou = pd.read_csv(
        SELECTED_DTOU_PATH
    )

    assert len(selected_dtou) == 400
    assert selected_dtou["LCLid"].is_unique
    assert (selected_dtou["cohort"] == "ToU").all()
    assert (
        selected_dtou["missing_halfhour_slots"] <= 1
    ).all()

    selected_dtou = (
        selected_dtou
        .sort_values("LCLid")
        .reset_index(drop=True)
    )

    dtou_ids = (
        selected_dtou["LCLid"]
        .astype(str)
        .tolist()
    )

    dtou_id_set = set(dtou_ids)

    user_to_col = {
        uid: i
        for i, uid in enumerate(dtou_ids)
    }

    # ------------------------------------------------------------
    # 3. Allocate matrix
    # ------------------------------------------------------------

    dtou_matrix = np.full(
        (EXPECTED_SLOTS, 400),
        np.nan,
        dtype=np.float64,
    )

    # ------------------------------------------------------------
    # 4. Audit counters
    # ------------------------------------------------------------

    selected_rows_2013 = 0

    duplicate_rows_removed = 0
    conflicting_duplicate_rows = 0

    wrong_cohort_rows = 0
    invalid_timestamp_rows = 0
    off_grid_rows = 0
    out_of_range_rows = 0
    nonfinite_rows = 0
    negative_rows = 0

    # ------------------------------------------------------------
    # 5. Scan raw archive
    # ------------------------------------------------------------

    print("=" * 80)
    print("BUILDING RAW LCL-dToU 2013 MATRIX")
    print("=" * 80)

    print("\nSelected households:", len(dtou_ids))
    print("Expected half-hour slots:", EXPECTED_SLOTS)

    with zipfile.ZipFile(ZIP_PATH, "r") as zf:

        csv_members = [
            name
            for name in zf.namelist()
            if name.lower().endswith(".csv")
        ]

        print(
            "CSV files to scan:",
            len(csv_members),
        )

        for file_idx, member in enumerate(
            csv_members,
            start=1,
        ):

            with zf.open(member) as file_obj:

                reader = pd.read_csv(
                    file_obj,
                    usecols=[
                        COL_ID,
                        COL_COHORT,
                        COL_TIME,
                        COL_KWH,
                    ],
                    chunksize=250_000,
                    low_memory=False,
                )

                for chunk in reader:

                    # Selected dToU users only
                    chunk[COL_ID] = (
                        chunk[COL_ID]
                        .astype(str)
                    )

                    chunk = chunk[
                        chunk[COL_ID].isin(
                            dtou_id_set
                        )
                    ].copy()

                    if len(chunk) == 0:
                        continue

                    # 2013 only
                    time_text = (
                        chunk[COL_TIME]
                        .astype(str)
                    )

                    chunk = chunk[
                        time_text.str.startswith(
                            "2013-"
                        )
                    ].copy()

                    if len(chunk) == 0:
                        continue

                    selected_rows_2013 += len(chunk)

                    # --------------------------------------------
                    # Cohort check
                    # --------------------------------------------

                    wrong_cohort = (
                        chunk[COL_COHORT]
                        .astype(str)
                        .str.strip()
                        != "ToU"
                    )

                    wrong_cohort_rows += int(
                        wrong_cohort.sum()
                    )

                    # --------------------------------------------
                    # Parse values
                    # --------------------------------------------

                    dt = pd.to_datetime(
                        chunk[COL_TIME],
                        errors="coerce",
                    )

                    values = pd.to_numeric(
                        chunk[COL_KWH],
                        errors="coerce",
                    )

                    values_np = values.to_numpy(
                        dtype=np.float64
                    )

                    invalid_ts = dt.isna()

                    nonfinite = ~np.isfinite(
                        values_np
                    )

                    negative = (
                        np.isfinite(values_np)
                        &
                        (values_np < 0)
                    )

                    invalid_timestamp_rows += int(
                        invalid_ts.sum()
                    )

                    nonfinite_rows += int(
                        nonfinite.sum()
                    )

                    negative_rows += int(
                        negative.sum()
                    )

                    # --------------------------------------------
                    # Timestamp → slot
                    # --------------------------------------------

                    delta_seconds = (
                        dt - START_2013
                    ).dt.total_seconds()

                    slot_float = (
                        delta_seconds / 1800.0
                    )

                    finite_slot = np.isfinite(
                        slot_float.to_numpy()
                    )

                    rounded_slot = np.rint(
                        slot_float.fillna(-1)
                    ).astype(np.int64)

                    off_grid = (
                        finite_slot
                        &
                        (
                            np.abs(
                                slot_float.to_numpy()
                                -
                                rounded_slot.to_numpy()
                            )
                            > 1e-9
                        )
                    )

                    out_of_range = (
                        finite_slot
                        &
                        (
                            (
                                rounded_slot.to_numpy()
                                < 0
                            )
                            |
                            (
                                rounded_slot.to_numpy()
                                >= EXPECTED_SLOTS
                            )
                        )
                    )

                    off_grid_rows += int(
                        off_grid.sum()
                    )

                    out_of_range_rows += int(
                        out_of_range.sum()
                    )

                    valid = (
                        (~wrong_cohort.to_numpy())
                        &
                        (~invalid_ts.to_numpy())
                        &
                        (~nonfinite)
                        &
                        (~negative)
                        &
                        (~off_grid)
                        &
                        (~out_of_range)
                    )

                    if not valid.any():
                        continue

                    temp = pd.DataFrame(
                        {
                            "LCLid":
                                chunk.loc[
                                    valid,
                                    COL_ID,
                                ]
                                .astype(str)
                                .to_numpy(),

                            "slot":
                                rounded_slot.loc[
                                    valid
                                ].to_numpy(
                                    dtype=np.int64
                                ),

                            "kwh":
                                values_np[valid],
                        }
                    )

                    # --------------------------------------------
                    # Duplicate consistency within chunk
                    # --------------------------------------------

                    dup_mask = temp.duplicated(
                        subset=[
                            "LCLid",
                            "slot",
                        ],
                        keep=False,
                    )

                    if dup_mask.any():

                        dup_groups = (
                            temp.loc[
                                dup_mask
                            ]
                            .groupby(
                                [
                                    "LCLid",
                                    "slot",
                                ],
                                sort=False,
                            )["kwh"]
                        )

                        conflicting_groups = (
                            dup_groups.nunique()
                            > 1
                        )

                        conflicting_duplicate_rows += int(
                            conflicting_groups.sum()
                        )

                    before_dedup = len(temp)

                    temp = temp.drop_duplicates(
                        subset=[
                            "LCLid",
                            "slot",
                            "kwh",
                        ],
                        keep="first",
                    )

                    duplicate_rows_removed += (
                        before_dedup
                        - len(temp)
                    )

                    # --------------------------------------------
                    # Insert in matrix
                    # --------------------------------------------

                    for uid, user_rows in temp.groupby(
                        "LCLid",
                        sort=False,
                    ):

                        col_idx = user_to_col[
                            uid
                        ]

                        slots = user_rows[
                            "slot"
                        ].to_numpy(
                            dtype=np.int64
                        )

                        vals = user_rows[
                            "kwh"
                        ].to_numpy(
                            dtype=np.float64
                        )

                        existing = dtou_matrix[
                            slots,
                            col_idx,
                        ]

                        already_seen = ~np.isnan(
                            existing
                        )

                        if already_seen.any():

                            duplicate_rows_removed += int(
                                already_seen.sum()
                            )

                            conflicts = (
                                existing[
                                    already_seen
                                ]
                                !=
                                vals[
                                    already_seen
                                ]
                            )

                            conflicting_duplicate_rows += int(
                                conflicts.sum()
                            )

                        new_rows = ~already_seen

                        dtou_matrix[
                            slots[new_rows],
                            col_idx,
                        ] = vals[
                            new_rows
                        ]

            if (
                file_idx == 1
                or file_idx % 20 == 0
                or file_idx == len(csv_members)
            ):

                print(
                    f"Scanned "
                    f"{file_idx:>3}/{len(csv_members)} files"
                )

    # ------------------------------------------------------------
    # 6. Quality checks
    # ------------------------------------------------------------

    print("\n" + "-" * 80)
    print("RAW DATA QUALITY CHECKS")
    print("-" * 80)

    print(
        "Selected 2013 rows scanned:",
        f"{selected_rows_2013:,}",
    )

    print(
        "Duplicate rows collapsed:",
        f"{duplicate_rows_removed:,}",
    )

    print(
        "Conflicting duplicate rows:",
        conflicting_duplicate_rows,
    )

    print(
        "Wrong-cohort rows:",
        wrong_cohort_rows,
    )

    print(
        "Invalid timestamp rows:",
        invalid_timestamp_rows,
    )

    print(
        "Off-grid rows:",
        off_grid_rows,
    )

    print(
        "Out-of-range rows:",
        out_of_range_rows,
    )

    print(
        "Non-finite consumption rows:",
        nonfinite_rows,
    )

    print(
        "Negative consumption rows:",
        negative_rows,
    )

    assert conflicting_duplicate_rows == 0
    assert wrong_cohort_rows == 0
    assert invalid_timestamp_rows == 0
    assert off_grid_rows == 0
    assert out_of_range_rows == 0
    assert nonfinite_rows == 0
    assert negative_rows == 0

    # ------------------------------------------------------------
    # 7. Verify missingness against fixed audit
    # ------------------------------------------------------------

    observed_missing_per_user = (
        np.isnan(dtou_matrix)
        .sum(axis=0)
    )

    expected_missing_per_user = (
        selected_dtou[
            "missing_halfhour_slots"
        ].to_numpy(
            dtype=np.int64
        )
    )

    assert np.array_equal(
        observed_missing_per_user,
        expected_missing_per_user,
    )

    zero_missing = int(
        (
            observed_missing_per_user == 0
        ).sum()
    )

    one_missing = int(
        (
            observed_missing_per_user == 1
        ).sum()
    )

    print("\n" + "-" * 80)
    print("SELECTED-HOUSEHOLD COVERAGE")
    print("-" * 80)

    print(
        "Households with zero missing:",
        zero_missing,
    )

    print(
        "Households with one missing:",
        one_missing,
    )

    print(
        "Households with >1 missing:",
        int(
            (
                observed_missing_per_user > 1
            ).sum()
        ),
    )

    print(
        "Total missing matrix cells:",
        int(
            np.isnan(dtou_matrix).sum()
        ),
    )

    assert zero_missing == 206
    assert one_missing == 194

    assert (
        observed_missing_per_user <= 1
    ).all()

    # ------------------------------------------------------------
    # 8. Missing timestamp report
    # ------------------------------------------------------------

    missing_records = []

    missing_rows, missing_cols = np.where(
        np.isnan(dtou_matrix)
    )

    for row_idx, col_idx in zip(
        missing_rows,
        missing_cols,
    ):

        missing_records.append(
            {
                "LCLid":
                    dtou_ids[col_idx],

                "timestamp":
                    FULL_GRID[row_idx],

                "slot":
                    int(row_idx),

                "is_first_slot":
                    bool(row_idx == 0),

                "is_last_slot":
                    bool(
                        row_idx
                        == EXPECTED_SLOTS - 1
                    ),
            }
        )

    missing_report_dtou = pd.DataFrame(
        missing_records
    )

    assert len(missing_report_dtou) == 194

    boundary_missing = (
        missing_report_dtou[
            "is_first_slot"
        ]
        |
        missing_report_dtou[
            "is_last_slot"
        ]
    )

    print(
        "\nMissing values at first/last annual timestamp:",
        int(
            boundary_missing.sum()
        ),
    )

    print(
        "\nFirst 10 missing observations:"
    )

    print(
        missing_report_dtou.head(10)
    )

    # ------------------------------------------------------------
    # 9. Save raw matrix and missing report
    # ------------------------------------------------------------

    dtou_matrix_df = pd.DataFrame(
        dtou_matrix,
        index=FULL_GRID,
        columns=dtou_ids,
    )

    dtou_matrix_df.index.name = "timestamp"

    dtou_matrix_df.to_csv(
        RAW_DTOU_MATRIX_PATH
    )

    missing_report_dtou.to_csv(
        DTOU_MISSING_REPORT_PATH,
        index=False,
    )

    # ------------------------------------------------------------
    # 10. Final report
    # ------------------------------------------------------------

    print("\n" + "=" * 80)
    print("RAW LCL-dToU MATRIX CONSTRUCTED")
    print("=" * 80)

    print(
        "\nMatrix shape:",
        dtou_matrix_df.shape,
    )

    print(
        "Expected shape:",
        (17_520, 400),
    )

    print(
        "Remaining NaNs:",
        int(
            dtou_matrix_df
            .isna()
            .sum()
            .sum()
        ),
    )

    print(
        "\nRaw matrix saved to:"
    )

    print(
        RAW_DTOU_MATRIX_PATH
    )

    print(
        "\nMissing-timestamp report saved to:"
    )

    print(
        DTOU_MISSING_REPORT_PATH
    )

    print(
        "Exact duplicates collapsed:",
        True,
    )


def impute_dtou_matrix(REBUILT_ROOT):
    # ============================================================
    # Finalize LCL-dToU
    #                causal one-step forward fill
    # ============================================================

    from pathlib import Path

    import numpy as np
    import pandas as pd

    # ------------------------------------------------------------
    # 1. Paths
    # ------------------------------------------------------------

    MATRIX_DIR = Path(
        str(REBUILT_ROOT / 'matrices')
    )

    DTOU_PRE_PATH = (
        MATRIX_DIR
        / "LCL_matrix_2013_400users_dToU_preimputation.csv"
    )

    DTOU_MISSING_REPORT_PATH = (
        MATRIX_DIR
        / "LCL_dToU_selected_400_missing_timestamp_report.csv"
    )

    DTOU_FINAL_PATH = (
        MATRIX_DIR
        / "LCL_matrix_2013_400users_dToU.csv"
    )

    DTOU_IMPUTATION_LOG_PATH = (
        MATRIX_DIR
        / "LCL_dToU_imputation_log.csv"
    )

    # ------------------------------------------------------------
    # 2. Load raw dToU matrix
    # ------------------------------------------------------------

    dtou_raw = pd.read_csv(
        DTOU_PRE_PATH,
        index_col="timestamp",
        parse_dates=["timestamp"],
    )

    dtou_raw.index.name = "timestamp"

    print("=" * 80)
    print("FINALIZING LCL-dToU")
    print("=" * 80)

    print(
        "\nRaw matrix shape:",
        dtou_raw.shape,
    )

    print(
        "Raw missing cells:",
        int(
            dtou_raw
            .isna()
            .sum()
            .sum()
        ),
    )

    assert dtou_raw.shape == (
        17_520,
        400,
    )

    assert int(
        dtou_raw
        .isna()
        .sum()
        .sum()
    ) == 194

    # ------------------------------------------------------------
    # 3. Preserve raw matrix
    # ------------------------------------------------------------

    dtou_final = dtou_raw.copy()

    # ------------------------------------------------------------
    # 4. Load fixed missing report
    # ------------------------------------------------------------

    missing_report_dtou = pd.read_csv(
        DTOU_MISSING_REPORT_PATH,
        parse_dates=["timestamp"],
    )

    assert len(
        missing_report_dtou
    ) == 194

    # ------------------------------------------------------------
    # 5. Apply causal one-step forward fill
    # ------------------------------------------------------------

    imputation_records = []

    for row in missing_report_dtou.itertuples(
        index=False
    ):

        uid = str(
            row.LCLid
        )

        timestamp = pd.Timestamp(
            row.timestamp
        )

        slot = int(
            row.slot
        )

        # Raw cell must be missing
        assert pd.isna(
            dtou_final.loc[
                timestamp,
                uid,
            ]
        )

        # No first-slot missing values
        assert slot > 0

        previous_timestamp = (
            dtou_final.index[
                slot - 1
            ]
        )

        previous_value = (
            dtou_final.iloc[
                slot - 1
            ][uid]
        )

        assert pd.notna(
            previous_value
        )

        # Next value retained only for audit.
        # It is NOT used for imputation.
        assert slot < (
            len(dtou_final) - 1
        )

        next_timestamp = (
            dtou_final.index[
                slot + 1
            ]
        )

        next_value = (
            dtou_final.iloc[
                slot + 1
            ][uid]
        )

        assert pd.notna(
            next_value
        )

        # Causal imputation
        dtou_final.loc[
            timestamp,
            uid,
        ] = previous_value

        imputation_records.append(
            {
                "LCLid":
                    uid,

                "missing_timestamp":
                    timestamp,

                "previous_timestamp":
                    previous_timestamp,

                "imputed_value":
                    float(
                        previous_value
                    ),

                "next_timestamp":
                    next_timestamp,

                "next_observed_value":
                    float(
                        next_value
                    ),

                "method":
                    "previous_halfhour_forward_fill",
            }
        )

    imputation_log_dtou = pd.DataFrame(
        imputation_records
    )

    # ------------------------------------------------------------
    # 6. Verify complete matrix
    # ------------------------------------------------------------

    remaining_nan = int(
        dtou_final
        .isna()
        .sum()
        .sum()
    )

    print(
        "\nRemaining NaNs:",
        remaining_nan,
    )

    assert remaining_nan == 0

    # ------------------------------------------------------------
    # 7. Verify only missing cells changed
    # ------------------------------------------------------------

    raw_values = dtou_raw.to_numpy(
        dtype=np.float64
    )

    final_values = dtou_final.to_numpy(
        dtype=np.float64
    )

    originally_observed = ~np.isnan(
        raw_values
    )

    observed_values_changed = int(
        np.sum(
            raw_values[
                originally_observed
            ]
            !=
            final_values[
                originally_observed
            ]
        )
    )

    print(
        "Originally observed cells changed:",
        observed_values_changed,
    )

    assert observed_values_changed == 0

    imputed_count = int(
        np.sum(
            np.isnan(raw_values)
            &
            np.isfinite(final_values)
        )
    )

    print(
        "Cells imputed:",
        imputed_count,
    )

    assert imputed_count == 194

    # ------------------------------------------------------------
    # 8. Final quality checks
    # ------------------------------------------------------------

    assert np.isfinite(
        final_values
    ).all()

    assert (
        final_values >= 0
    ).all()

    assert dtou_final.index.is_unique
    assert dtou_final.columns.is_unique
    assert dtou_final.index.is_monotonic_increasing

    expected_grid = pd.date_range(
        "2013-01-01 00:00:00",
        "2013-12-31 23:30:00",
        freq="30min",
    )

    assert dtou_final.index.equals(
        expected_grid
    )

    # ------------------------------------------------------------
    # 9. Save final matrix and audit log
    # ------------------------------------------------------------

    dtou_final.to_csv(
        DTOU_FINAL_PATH
    )

    imputation_log_dtou.to_csv(
        DTOU_IMPUTATION_LOG_PATH,
        index=False,
    )

    # ------------------------------------------------------------
    # 10. Final report
    # ------------------------------------------------------------

    total_cells = (
        dtou_final.shape[0]
        *
        dtou_final.shape[1]
    )

    imputation_percentage = (
        100.0
        * imputed_count
        / total_cells
    )

    print("\n" + "=" * 80)
    print("FINAL LCL-dToU MATRIX COMPLETE")
    print("=" * 80)

    print(
        "\nFinal shape:",
        dtou_final.shape,
    )

    print(
        "Expected shape:",
        (17_520, 400),
    )

    print(
        "Remaining NaNs:",
        remaining_nan,
    )

    print(
        "Imputed cells:",
        imputed_count,
    )

    print(
        "Imputed fraction:",
        f"{imputation_percentage:.6f}%",
    )

    print(
        "Observed cells modified:",
        observed_values_changed,
    )

    print(
        "\nFinal matrix saved to:"
    )

    print(
        DTOU_FINAL_PATH
    )

    print(
        "\nImputation audit log saved to:"
    )

    print(
        DTOU_IMPUTATION_LOG_PATH
    )


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def reference_paths(reference_root, output_root):
    """Map reconstructed outputs to their repository reference paths."""
    pairs = []
    for tag, cohort in [("Std", "lcl_std"), ("dToU", "lcl_dtou")]:
        base = reference_root / "data" / cohort / "preprocessing"
        name = f"LCL_{tag}_selected_400_users_seed42.csv"
        pairs.append((output_root / "selected_users" / name,
                      base / "data_preparation" / name, "users"))
        for suffix in ("_preimputation", ""):
            name = f"LCL_matrix_2013_400users_{tag}{suffix}.csv"
            pairs.append((output_root / "matrices" / name, base / name, "matrix"))
    return pairs


def verify_reference(reference_root, output_root):
    """Compare identifiers, timestamp order and numerical values."""
    for rebuilt, reference, kind in reference_paths(reference_root, output_root):
        if kind == "users":
            expected = pd.read_csv(reference)["LCLid"].astype(str).tolist()
            actual = pd.read_csv(rebuilt)["LCLid"].astype(str).tolist()
            if expected != actual or len(actual) != 400:
                raise ValueError(f"Household identifiers differ: {rebuilt.name}")
        else:
            expected = pd.read_csv(reference, index_col=0)
            actual = pd.read_csv(rebuilt, index_col=0)
            if (actual.shape != (17520, 400)
                    or not actual.columns.equals(expected.columns)
                    or not actual.index.equals(expected.index)
                    or not np.array_equal(actual.to_numpy(), expected.to_numpy(), equal_nan=True)):
                raise ValueError(f"Matrix differs: {rebuilt.name}")
        print(f"VERIFIED | {rebuilt.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Original ZIP containing 168 interval-reading CSV files")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory for reconstructed artifacts")
    parser.add_argument("--reference", type=Path,
                        help="Optional repository root containing reference matrices")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input not found: {args.input}")
    if args.output_dir.exists():
        parser.error("Output directory already exists; specify a new directory.")
    if args.reference is not None:
        for _, reference, _ in reference_paths(args.reference, args.output_dir):
            if not reference.is_file():
                parser.error(f"Reference not found: {reference}")

    print(f"NumPy: {np.__version__}; pandas: {pd.__version__}")
    print(f"Input SHA-256: {sha256_file(args.input)}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    audit = audit_households(args.input, args.output_dir)
    candidates = audit_duplicate_consistency(args.input, args.output_dir, audit)
    del audit
    gc.collect()
    select_households(args.output_dir, candidates)
    del candidates
    gc.collect()
    build_std_matrix(args.input, args.output_dir)
    impute_std_matrix(args.output_dir)
    gc.collect()
    build_dtou_matrix(args.input, args.output_dir)
    impute_dtou_matrix(args.output_dir)
    gc.collect()
    if args.reference is not None:
        verify_reference(args.reference, args.output_dir)
    print(f"Output directory: {args.output_dir}")


if __name__ == "__main__":
    main()
