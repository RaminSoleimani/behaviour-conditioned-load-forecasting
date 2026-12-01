"""Construct the annual SGSC consumption matrix from the original interval CSV.

The original matrix construction algorithm is retained. The command-line
interface adds portable paths, output safeguards and reference verification.
"""
import os
import numpy as np
import pandas as pd

RAW_METER_COL = " GENERAL_SUPPLY_KWH"   # Original source header
CLEAN_METER_COL = "GENERAL_SUPPLY_KWH"  # Normalised column name

def build_matrix(input_path,
                 year=2012,
                 n_users=200,
                 seed=123,
                 out_dir="sgsc_matrix_out",
                 chunksize=500_000,
                 dayfirst=False):
    """
    Build a clean [timestamps x users] matrix for one year:
      - 100% coverage users (no NaNs, no missing timestamps) on the YEAR'S ACTUAL half-hour grid
      - random sample of n_users with fixed seed
      - handles DST and duplicate rows
    Outputs:
      - SGSC_selected_users_<year>.csv
      - SGSC_matrix_<year>_<n>users.csv.gz
    Returns: pandas.DataFrame or None
    """
    os.makedirs(out_dir, exist_ok=True)
    usecols = ["CUSTOMER_ID", "READING_DATETIME", RAW_METER_COL]

    print("=== SGSC matrix (DST-robust, no-NaN, perfect coverage) ===")
    print(f"File  : {input_path}")
    print(f"Year  : {year}")
    print(f"Users : {n_users} (random sample, seed={seed})")
    print(f"Chunks: {chunksize}")
    print(f"dayfirst={dayfirst}\n")

    # ---------- PASS 0: collect the year's ACTUAL timestamp grid (handles DST) ----------
    print("[0/3] Building master timestamp index from data (robust to DST)...")
    ts_parts = []
    reader0 = dict(
        usecols=["READING_DATETIME"],  # only need timestamps for this pass
        chunksize=chunksize,
        on_bad_lines="skip",
        engine="c",
    )
    for ch in pd.read_csv(input_path, **reader0):
        ch.columns = ch.columns.str.strip()
        # Parse timestamps using the original date convention
        dt = pd.to_datetime(ch["READING_DATETIME"], errors="coerce", dayfirst=dayfirst)
        dt = dt[(dt.dt.year == year)]
        if not dt.empty:
            ts_parts.append(dt)

    if not ts_parts:
        print("No timestamps found for that year. Check parsing / year.")
        return None

    all_ts = pd.concat(ts_parts, ignore_index=True)
    # Floor to 30-min to remove second-level jitter, then unique/sort
    all_ts = all_ts.dt.floor("30min")
    master_index = pd.Index(sorted(all_ts.dropna().unique()))
    print(f"Master index length for {year}: {len(master_index)} (DST-aware)\n")

    # ---------- PASS 1: count rows & NaNs per user on that year ----------
    print("[1/3] Scanning counts & NaNs per user...")
    row_counts, nan_counts = {}, {}
    reader1 = dict(
        usecols=usecols,
        chunksize=chunksize,
        dtype={"CUSTOMER_ID": "int64"},
        on_bad_lines="skip",
        engine="c",
    )
    for chunk in pd.read_csv(input_path, **reader1):
        chunk.columns = chunk.columns.str.strip()
        # normalize meter column name
        chunk.rename(columns={RAW_METER_COL: CLEAN_METER_COL}, inplace=True)

        # parse datetime
        chunk["READING_DATETIME"] = pd.to_datetime(
            chunk["READING_DATETIME"], errors="coerce", dayfirst=dayfirst
        )
        chunk = chunk.dropna(subset=["READING_DATETIME"])

        # keep target year only & snap to 30-min
        mask_year = chunk["READING_DATETIME"].dt.year == year
        if not mask_year.any():
            continue
        sub = chunk.loc[mask_year, ["CUSTOMER_ID", "READING_DATETIME", CLEAN_METER_COL]]
        sub["READING_DATETIME"] = sub["READING_DATETIME"].dt.floor("30min")

        # count rows and NaNs
        counts = sub.groupby("CUSTOMER_ID").size()
        nans = sub[CLEAN_METER_COL].isna().groupby(sub["CUSTOMER_ID"]).sum()

        for uid, c in counts.items():
            row_counts[uid] = row_counts.get(uid, 0) + int(c)
        for uid, n in nans.items():
            nan_counts[uid] = nan_counts.get(uid, 0) + int(n)

    if not row_counts:
        print("No rows for that year after parsing. Exiting.")
        return None

    stats = pd.DataFrame({
        "rows": pd.Series(row_counts, dtype="int64"),
        "nans": pd.Series(nan_counts, dtype="int64")
    }).fillna(0).astype(int)

    # a first pass filter: non-empty and zero NaNs (exactness validated after pivot)
    # (we can't trust 'rows == len(master_index)' yet because duplicates can inflate counts)
    candidates = stats.index[(stats["rows"] > 0) & (stats["nans"] == 0)].tolist()
    print(f"Candidate users with zero NaNs: {len(candidates)}")

    if not candidates:
        print("No users with zero NaNs. Exiting.")
        return None

    # ---------- PASS 2: load only candidates, de-dup, aggregate, then pivot ----------
    print("[2/3] Loading candidate users, aggregating duplicates, pivoting...")
    frames = []
    cand_set = set(candidates)
    reader2 = dict(
        usecols=usecols,
        chunksize=chunksize,
        dtype={"CUSTOMER_ID": "int64"},
        on_bad_lines="skip",
        engine="c",
    )
    for chunk in pd.read_csv(input_path, **reader2):
        chunk.columns = chunk.columns.str.strip()
        chunk.rename(columns={RAW_METER_COL: CLEAN_METER_COL}, inplace=True)

        # parse & filter
        chunk["READING_DATETIME"] = pd.to_datetime(
            chunk["READING_DATETIME"], errors="coerce", dayfirst=dayfirst
        )
        chunk = chunk.dropna(subset=["READING_DATETIME"])
        mask_year = chunk["READING_DATETIME"].dt.year == year
        if not mask_year.any():
            continue
        sub = chunk.loc[mask_year, ["CUSTOMER_ID", "READING_DATETIME", CLEAN_METER_COL]]
        sub = sub[sub["CUSTOMER_ID"].isin(cand_set)]
        if sub.empty:
            continue

        # snap to 30-min, drop NaNs
        sub["READING_DATETIME"] = sub["READING_DATETIME"].dt.floor("30min")
        sub = sub.dropna(subset=[CLEAN_METER_COL])

        # aggregate duplicates (take mean) per (user, ts)
        sub = (
            sub.groupby(["CUSTOMER_ID", "READING_DATETIME"], as_index=False)[CLEAN_METER_COL]
               .mean()
        )
        frames.append(sub)

    if not frames:
        print("No data for candidates. Exiting.")
        return None

    # concat & final dedup (already aggregated but safe)
    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["CUSTOMER_ID", "READING_DATETIME"], keep="first")

    # pivot to wide, then align to the master_index (DST-aware)
    wide_all = (
        df.pivot(index="READING_DATETIME", columns="CUSTOMER_ID", values=CLEAN_METER_COL)
          .sort_index()
          .reindex(index=master_index)
    )

    # **Perfect coverage users**: columns with NO NaNs and full length == master_index
    perfect_mask = ~wide_all.isna().any(axis=0)
    perfect_users = wide_all.columns[perfect_mask].tolist()
    print(f"Users with PERFECT coverage on real-year grid (no NaNs): {len(perfect_users)}")

    if not perfect_users:
        print("No perfect users after DST-aware check. Try a different year.")
        return None

    # sample N users randomly with fixed seed
    rng = np.random.default_rng(seed)
    if len(perfect_users) >= n_users:
        chosen = sorted(list(rng.choice(perfect_users, size=n_users, replace=False)))
    else:
        chosen = sorted(perfect_users)
        print(f"Only {len(chosen)} perfect users available (< requested {n_users}).")

    # final matrix: real-year index × chosen users
    wide = wide_all[chosen]

    # ---------- PASS 3: save ----------
    sel_path = os.path.join(out_dir, f"SGSC_selected_users_{year}.csv")
    pd.Series(chosen, name="CUSTOMER_ID").to_csv(sel_path, index=False)
    out_path = os.path.join(out_dir, f"SGSC_matrix_{year}_{wide.shape[1]}users.csv.gz")
    wide.to_csv(out_path, float_format="%.6f", compression="gzip")

    print(f"\nSaved users → {sel_path}")
    print(f"Saved matrix → {out_path}")
    print(f"Matrix shape: {wide.shape[0]} rows × {wide.shape[1]} users "
          f"(rows = len(master_index) = {len(master_index)})")
    print("Matrix construction complete.")
    return wide



def main():
    import argparse
    import hashlib
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path,
                        help="Extracted electricity interval-reading CSV")
    parser.add_argument("--output-dir", required=True, type=Path,
                        help="New directory for reconstructed artifacts")
    parser.add_argument("--reference", type=Path,
                        help="Optional original annual matrix for exact comparison")
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"Input not found: {args.input}")
    if args.output_dir.exists():
        parser.error("Output directory already exists; specify a new directory.")
    if args.reference is not None and not args.reference.is_file():
        parser.error(f"Reference not found: {args.reference}")

    print(f"NumPy: {np.__version__}; pandas: {pd.__version__}")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    matrix = build_matrix(
        input_path=str(args.input), year=2013, n_users=400, seed=123,
        out_dir=str(args.output_dir), chunksize=500_000, dayfirst=False,
    )
    if matrix is None or matrix.shape != (17518, 400):
        raise SystemExit("Unexpected matrix dimensions; inspect the source and outputs.")

    # Compare the original six-decimal CSV representation rather than the
    # pre-export floating-point values returned by build_matrix.
    compressed = args.output_dir / "SGSC_matrix_2013_400users.csv.gz"
    reconstructed = pd.read_csv(compressed, index_col=0)
    if reconstructed.isna().any().any():
        raise SystemExit("Unexpected missing consumption values.")
    print(f"Reconstructed matrix shape: {reconstructed.shape}")

    if args.reference is None:
        print("Reference comparison not performed (no reference supplied).")
        return

    h = hashlib.sha256()
    with args.reference.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    expected = "0767365fcb1760b41f705dc8bf6b4e38ac7a92d729fcc93f6b7b0267bb00f7b5"
    print("Reference SHA-256:", h.hexdigest())
    if h.hexdigest() != expected:
        raise SystemExit("Reference checksum differs from the experiment manifest.")
    reference = pd.read_csv(args.reference, index_col=0)
    if not reconstructed.columns.equals(reference.columns):
        raise SystemExit("Household identifiers or their ordering differ.")
    if not pd.to_datetime(reconstructed.index).equals(pd.to_datetime(reference.index)):
        raise SystemExit("Timestamps or their ordering differ.")
    if not np.array_equal(reconstructed.to_numpy(), reference.to_numpy()):
        difference = np.max(np.abs(reconstructed.to_numpy() - reference.to_numpy()))
        raise SystemExit(f"Consumption values differ; maximum absolute difference: {difference}")
    print("Reference comparison: exact match (households, timestamps, consumption values).")


if __name__ == "__main__":
    main()
