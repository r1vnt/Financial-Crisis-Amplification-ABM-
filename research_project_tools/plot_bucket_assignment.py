from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent.parent
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from load_financial_data import OUTPUT_FILE, get_financial_data


DEFAULT_OUTPUT_IMAGE = PROJECT_DIR / "02_figures" / "00_funding_bucket_assignments.png"
DEFAULT_OUTPUT_MANIFEST = PROJECT_DIR / "01_data" / "funding_bucket_manifest.csv"


def plot_bucket_assignments(
    input_path: str | Path,
    output_image_path: str | Path = DEFAULT_OUTPUT_IMAGE,
    output_manifest_path: str | Path | None = DEFAULT_OUTPUT_MANIFEST,
    date_col: str = "Dates",
    figsize: tuple[int, int] = (12, 8)
) -> pd.DataFrame:


    input_path = Path(input_path)
    output_image_path = Path(output_image_path)

    df = pd.read_csv(input_path, nrows=1, low_memory=False)

    records = []

    for col in df.columns:
        if col == date_col:
            continue

        parts = [part.strip() for part in col.split("|")]

        if len(parts) != 5:
            print(f"Skipping column with unexpected format: {col}")
            continue

        bucket, region, name, ticker, field = parts

        records.append({
            "original_column": col,
            "bucket": bucket,
            "region": region,
            "name": name,
            "ticker": ticker,
            "field": field
        })

    manifest = pd.DataFrame(records)

    if output_manifest_path is not None:
        output_manifest_path = Path(output_manifest_path)
        output_manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest.to_csv(output_manifest_path, index=False)

    count_table = (
        manifest
        .groupby(["bucket", "region"])
        .size()
        .unstack(fill_value=0)
    )

    bucket_totals = count_table.sum(axis=1).sort_values(ascending=True)
    count_table = count_table.loc[bucket_totals.index]

    ax = count_table.plot(
        kind="barh",
        stacked=True,
        figsize=figsize,
    )

    for row_index, total in enumerate(bucket_totals.loc[count_table.index]):
        ax.text(total + 0.5, row_index, str(int(total)), va="center", fontsize=9)

    ax.set_xlim(0, bucket_totals.max() * 1.08)
    ax.set_xlabel("Number of Columns")
    ax.set_ylabel("Funding Bucket")
    ax.set_title("Assignment of Variables to Funding Buckets by Region")
    ax.legend(title="Region", bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()

    output_image_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_image_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Generated PNG: {output_image_path.resolve()}")

    return manifest


if __name__ == "__main__":
    input_file = OUTPUT_FILE
    if not input_file.exists():
        print(f"{input_file} not found. Building it from Excel files...")
        input_file = get_financial_data()

    plot_bucket_assignments(
        input_path=input_file,
        output_image_path=DEFAULT_OUTPUT_IMAGE,
        output_manifest_path=DEFAULT_OUTPUT_MANIFEST,
    )
