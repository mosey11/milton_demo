
import numpy as np
import pandas as pd
import os

RNG = np.random.default_rng(42)

def make_youtube(n: int) -> pd.DataFrame:
    ages = RNG.choice(range(15, 75), size=n)
    genders = RNG.choice(["M", "F"], size=n)
    devices = RNG.choice(["mobile", "desktop", "tv"], size=n, p=[0.5, 0.3, 0.2])
    genres = RNG.choice(["gaming", "news", "music", "kids", "sports", "lifestyle"], size=n)
    watch_time = RNG.gamma(shape=2.0, scale=5.0, size=n)
    views = RNG.poisson(1.5, size=n) + 1
    return pd.DataFrame({
        "user_id": np.arange(n),
        "age": ages,
        "gender": genders,
        "device": devices,
        "genre": genres,
        "watch_time_min": watch_time,
        "views": views,
    })

def make_ctv(n: int) -> pd.DataFrame:
    age_band = RNG.choice(["P14_24", "P25_39", "P40_54", "P55P"], size=n, p=[0.2,0.35,0.25,0.2])
    gender_id = RNG.choice([0,1], size=n)
    platform_device = RNG.choice(["CTV_BIGSCREEN", "MOBILE_APP", "WEB"], size=n, p=[0.6,0.25,0.15])
    content_category = RNG.choice(["DRAMA", "NEWS_CURR_AFF", "SPORT", "REALITY", "CHILDREN", "ENT_OTHER"], size=n)
    minutes_watched = RNG.gamma(shape=2.5, scale=6.0, size=n)
    streams = RNG.poisson(1.2, size=n) + 1
    return pd.DataFrame({
        "household_stream_id": np.arange(n),
        "age_band": age_band,
        "gender_id": gender_id,
        "platform_device": platform_device,
        "content_category": content_category,
        "minutes_watched": minutes_watched,
        "stream_count": streams,
    })

def make_publisher(n: int) -> pd.DataFrame:
    dem_seg = RNG.choice(
        ["W18-34", "M18-34", "P35-49", "P50+", "ALL18-54"],
        size=n,
        p=[0.18,0.16,0.32,0.2,0.14]
    )
    topic = RNG.choice(["Politics", "Sport", "Celebrities", "Finance", "Tech", "Lifestyle"], size=n)
    device_type = RNG.choice(["phone", "tablet", "pc"], size=n, p=[0.55,0.2,0.25])
    read_duration = RNG.gamma(shape=1.8, scale=4.0, size=n)
    pageviews = RNG.poisson(1.8, size=n) + 1
    return pd.DataFrame({
        "panel_id": np.arange(n),
        "demographic_segment": dem_seg,
        "topic": topic,
        "device_type": device_type,
        "read_duration_min": read_duration,
        "pageviews": pageviews,
    })

def main():
    os.makedirs("data/raw", exist_ok=True)
    n = 200000
    print("Generating synthetic datasets with", n, "rows each")
    make_youtube(n).to_parquet("data/raw/youtube.parquet")
    make_ctv(n).to_parquet("data/raw/ctv.parquet")
    make_publisher(n).to_parquet("data/raw/publisher.parquet")
    print("Done. Files in data/raw")

if __name__ == "__main__":
    main()
