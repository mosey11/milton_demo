import duckdb
import pandas as pd
import numpy as np
import os

DB_PATH = "data/alignment.duckdb"

DIMS_TO_ALIGN = ["age_band_std", "genre_std"]  # you can add "device_std" later if you want
N_ITER = 6  # number of raking iterations


def rake_platform_weights(df: pd.DataFrame) -> pd.DataFrame:
    """
    Iterative proportional fitting (raking) over age_band_std and genre_std
    so that each platform's distribution moves towards the global target distribution.

    df: combined table with columns:
        platform, age_band_std, genre_std, events
    Returns df with an extra column 'events_aligned'.
    """
    # Start with weight = events
    df = df.copy()
    df["weight"] = df["events"].astype(float)

    # Precompute global targets for each dimension separately
    global_age = (
        df.groupby("age_band_std")["weight"].sum()
        .pipe(lambda s: s / s.sum())
    )
    global_genre = (
        df.groupby("genre_std")["weight"].sum()
        .pipe(lambda s: s / s.sum())
    )

    # To avoid division by zero
    eps = 1e-9

    for it in range(N_ITER):
        # 1) Align age distribution per platform to global_age
        for platform in df["platform"].unique():
            mask_p = df["platform"] == platform
            sub = df.loc[mask_p]

            # current age distribution for this platform
            age_totals = sub.groupby("age_band_std")["weight"].sum()
            platform_total = age_totals.sum()

            if platform_total <= 0:
                continue

            age_probs = age_totals / (platform_total + eps)

            # compute adjustment factors per age band
            factors_age = {}
            for age in global_age.index:
                target = global_age.get(age, 0.0)
                current = age_probs.get(age, eps)
                if current <= 0:
                    # if current is zero but target > 0, give a big bump
                    factors_age[age] = 1.5
                else:
                    factors_age[age] = float(target / (current + eps))

            # apply adjustment
            for age, factor in factors_age.items():
                mask_pa = mask_p & (df["age_band_std"] == age)
                df.loc[mask_pa, "weight"] *= factor

        # 2) Align genre distribution per platform to global_genre
        for platform in df["platform"].unique():
            mask_p = df["platform"] == platform
            sub = df.loc[mask_p]

            genre_totals = sub.groupby("genre_std")["weight"].sum()
            platform_total = genre_totals.sum()

            if platform_total <= 0:
                continue

            genre_probs = genre_totals / (platform_total + eps)

            factors_genre = {}
            for g in global_genre.index:
                target = global_genre.get(g, 0.0)
                current = genre_probs.get(g, eps)
                if current <= 0:
                    factors_genre[g] = 1.5
                else:
                    factors_genre[g] = float(target / (current + eps))

            for g, factor in factors_genre.items():
                mask_pg = mask_p & (df["genre_std"] == g)
                df.loc[mask_pg, "weight"] *= factor

        # Optional: normalise each platform back to its original total volume
        platform_orig = df.groupby("platform")["events"].sum()
        platform_new = df.groupby("platform")["weight"].sum()
        scale = (platform_orig / (platform_new + eps)).to_dict()
        df["weight"] *= df["platform"].map(scale)

    df["events_aligned"] = df["weight"]
    return df


def run_alignment():
    os.makedirs("data/aligned", exist_ok=True)
    con = duckdb.connect(DB_PATH, read_only=False)

    combined = con.execute("SELECT * FROM combined").fetchdf()

    # We only need platform, age_band_std, genre_std, events for alignment,
    # but we keep all columns so the dashboard can still slice by device etc.
    aligned_df = rake_platform_weights(combined)

    aligned_df.to_parquet("data/aligned/combined_aligned.parquet")
    con.execute("""
        CREATE OR REPLACE TABLE combined_aligned AS
        SELECT * FROM read_parquet('data/aligned/combined_aligned.parquet')
    """)
    print("Wrote aligned parquet and table 'combined_aligned'")


if __name__ == "__main__":
    run_alignment()
