
import pandas as pd
import duckdb
import os

DB_PATH = "data/alignment.duckdb"

def age_band_from_age(age: int) -> str:
    if age < 25:
        return "P14_24"
    if age < 40:
        return "P25_39"
    if age < 55:
        return "P40_54"
    return "P55P"

def std_genre_from_youtube(g: str) -> str:
    mapping = {
        "gaming": "ENTERTAINMENT",
        "music": "ENTERTAINMENT",
        "kids": "CHILDREN",
        "sports": "SPORT",
        "lifestyle": "LIFESTYLE",
        "news": "NEWS",
    }
    return mapping.get(g, "OTHER")

def std_genre_from_ctv(c: str) -> str:
    mapping = {
        "DRAMA": "ENTERTAINMENT",
        "NEWS_CURR_AFF": "NEWS",
        "SPORT": "SPORT",
        "REALITY": "ENTERTAINMENT",
        "CHILDREN": "CHILDREN",
        "ENT_OTHER": "ENTERTAINMENT",
    }
    return mapping.get(c, "OTHER")

def std_genre_from_topic(t: str) -> str:
    mapping = {
        "Politics": "NEWS",
        "Sport": "SPORT",
        "Celebrities": "ENTERTAINMENT",
        "Finance": "NEWS",
        "Tech": "LIFESTYLE",
        "Lifestyle": "LIFESTYLE",
    }
    return mapping.get(t, "OTHER")

def std_device(d: str) -> str:
    d = d.lower()
    if "tv" in d or "bigscreen" in d:
        return "TV"
    if "mobile" in d or "phone" in d:
        return "MOBILE"
    if "tablet" in d:
        return "TABLET"
    if "pc" in d or "desktop" in d or "web" in d:
        return "DESKTOP"
    return "OTHER"

def standardise():
    os.makedirs("data/refined", exist_ok=True)
    con = duckdb.connect(DB_PATH)

    yt = pd.read_parquet("data/raw/youtube.parquet")
    yt["age_band_std"] = yt["age"].apply(age_band_from_age)
    yt["genre_std"] = yt["genre"].apply(std_genre_from_youtube)
    yt["device_std"] = yt["device"].apply(std_device)
    yt_std = yt[["user_id", "age_band_std", "gender", "device_std", "genre_std", "watch_time_min", "views"]].copy()
    yt_std["platform"] = "YOUTUBE"
    yt_std.rename(columns={
        "user_id": "unit_id",
        "gender": "gender_raw",
        "watch_time_min": "duration_min",
        "views": "events",
    }, inplace=True)

    ctv = pd.read_parquet("data/raw/ctv.parquet")
    ctv["age_band_std"] = ctv["age_band"]
    ctv["genre_std"] = ctv["content_category"].apply(std_genre_from_ctv)
    ctv["device_std"] = ctv["platform_device"].apply(std_device)
    ctv["gender_raw"] = ctv["gender_id"].map({0: "F", 1: "M"})
    ctv_std = ctv[[
        "household_stream_id", "age_band_std", "gender_raw", "device_std",
        "genre_std", "minutes_watched", "stream_count"
    ]].copy()
    ctv_std["platform"] = "CTV"
    ctv_std.rename(columns={
        "household_stream_id": "unit_id",
        "minutes_watched": "duration_min",
        "stream_count": "events",
    }, inplace=True)

    pub = pd.read_parquet("data/raw/publisher.parquet")

    def seg_to_age_band(seg: str) -> str:
        if "18-34" in seg:
            return "P14_24"
        if "35-49" in seg:
            return "P25_39"
        if "50+" in seg:
            return "P55P"
        return "P25_39"

    def seg_to_gender(seg: str) -> str:
        if seg.startswith("W"):
            return "F"
        if seg.startswith("M"):
            return "M"
        return "P"

    pub["age_band_std"] = pub["demographic_segment"].apply(seg_to_age_band)
    pub["gender_raw"] = pub["demographic_segment"].apply(seg_to_gender)
    pub["genre_std"] = pub["topic"].apply(std_genre_from_topic)
    pub["device_std"] = pub["device_type"].apply(std_device)
    pub_std = pub[[
        "panel_id", "age_band_std", "gender_raw", "device_std",
        "genre_std", "read_duration_min", "pageviews"
    ]].copy()
    pub_std["platform"] = "PUBLISHER"
    pub_std.rename(columns={
        "panel_id": "unit_id",
        "read_duration_min": "duration_min",
        "pageviews": "events",
    }, inplace=True)

    combined = pd.concat([yt_std, ctv_std, pub_std], ignore_index=True)
    combined.to_parquet("data/refined/combined.parquet")
    con.execute("CREATE OR REPLACE TABLE combined AS SELECT * FROM combined")
    print("Wrote combined parquet and DuckDB table 'combined'")

if __name__ == "__main__":
    standardise()
