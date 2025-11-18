
import duckdb
from scipy.stats import chisquare

DB_PATH = "data/alignment.duckdb"

def compare_pre_post(con, dims):
    group_expr = ", ".join(dims)
    pre = con.execute(f"""
        SELECT {group_expr}, SUM(events) as events
        FROM combined
        GROUP BY {group_expr}
    """).fetchdf()
    post = con.execute(f"""
        SELECT {group_expr}, SUM(events_aligned) as events
        FROM combined_aligned
        GROUP BY {group_expr}
    """).fetchdf()

    merged = pre.merge(post, on=dims, how="inner", suffixes=("_pre", "_post"))
    pre_vals = merged["events_pre"].values
    post_vals = merged["events_post"].values
    if pre_vals.sum() == 0 or post_vals.sum() == 0:
        print("Nothing to compare for", dims)
        return
    pre_probs = pre_vals / pre_vals.sum()
    post_probs = post_vals / post_vals.sum()
    stat, p = chisquare(post_probs, pre_probs)
    print(f"Chi square for {dims}: stat={stat:.4f} p={p:.4f}")

def main():
    con = duckdb.connect(DB_PATH, read_only=True)
    compare_pre_post(con, ["age_band_std"])
    compare_pre_post(con, ["age_band_std", "gender_raw"])
    compare_pre_post(con, ["age_band_std", "gender_raw", "genre_std"])

if __name__ == "__main__":
    main()
