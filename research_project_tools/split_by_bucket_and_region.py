from pathlib import Path
import re
import pandas as pd
from helpers import clean_filename


def split_by_bucket_and_region(
    input_path: str | Path,
    output_dir: str | Path,
    date_col: str = "Dates",
    overwrite: bool = False,
) -> dict[tuple[str, str], Path]:

    input_path = Path(input_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(input_path, low_memory=False)

    if date_col not in df.columns:
        raise ValueError(f"Could not find date column: {date_col}")

    bucket_region_map = {}

    for col in df.columns:
        if col == date_col:
            continue

        parts = [part.strip() for part in col.split("|")]

        if len(parts) != 5:
            print(f"Skipping column with unexpected format: {col}")
            continue

        bucket = parts[0]
        region = parts[1]

        key = (bucket, region)
        bucket_region_map.setdefault(key, []).append(col)

    saved_files = {}

    for (bucket, region), columns in bucket_region_map.items():
        safe_bucket = clean_filename(bucket)
        safe_region = clean_filename(region)

        bucket_folder = output_dir / safe_bucket
        bucket_folder.mkdir(parents=True, exist_ok=True)

        output_path = bucket_folder / f"{safe_bucket}_{safe_region}.csv"
        if output_path.exists() and not overwrite:
            saved_files[(bucket, region)] = output_path
            print(f"Using existing {bucket} / {region}: {output_path}")
            continue

        output_df = df[[date_col] + columns].copy()
        temp_path = output_path.with_suffix(".tmp")
        output_df.to_csv(temp_path, index=False)
        temp_path.replace(output_path)

        saved_files[(bucket, region)] = output_path
        print(
            f"Saved {bucket} / {region}: "
            f"{output_path} ({len(columns)} series)"
        )

    return saved_files

