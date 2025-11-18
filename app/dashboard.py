import duckdb
import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from itertools import product

# ======================================================
# BASIC SETUP
# ======================================================

DB_PATH = "data/alignment.duckdb"

PLATFORM_LABELS = {
    "YOUTUBE": "Online Video",
    "CTV": "Streaming TV (Big Screen)",
    "PUBLISHER": "News and Content Sites",
}

DIM_OPTIONS = {
    "Age": "age_band_std",
    "Gender": "gender_raw",
    "Content genre": "genre_std",
}

st.set_page_config(page_title="Audience Harmony", layout="wide")

st.title("Audience Harmony")
st.caption(
    "A compact planning tool to understand channel roles, check alignment quality, test mixes, "
    "and judge how stable your audience data really is."
)


# ======================================================
# CACHED DATABASE ACCESS
# ======================================================

@st.cache_resource(show_spinner=False)
def get_connection():
    """Create a single read only connection to DuckDB."""
    return duckdb.connect(DB_PATH, read_only=True)


@st.cache_data(show_spinner=False)
def load_table(table_name: str) -> pd.DataFrame:
    """
    Load a full DuckDB table into memory and cache it.

    If the table does not exist, return an empty frame.
    """
    con = get_connection()
    try:
        return con.execute(f"SELECT * FROM {table_name}").fetchdf()
    except Exception:
        return pd.DataFrame()


# Core tables in memory
combined_df = load_table("combined")
aligned_df = load_table("combined_aligned")


# ======================================================
# GENERAL HELPERS
# ======================================================

def available_platforms(df: pd.DataFrame):
    if df.empty or "platform" not in df.columns:
        return []
    return sorted(df["platform"].dropna().unique().tolist())


def format_percent(x) -> str:
    if x is None or isinstance(x, float) and np.isnan(x):
        return "n/a"
    return f"{float(x):0.1f} %"


def apply_channel_filter(dist_df: pd.DataFrame, allowed_platforms) -> pd.DataFrame:
    if not allowed_platforms or dist_df.empty:
        return dist_df
    return dist_df[dist_df["platform"].isin(allowed_platforms)].copy()


# ======================================================
# ANALYTICAL HELPERS
# ======================================================

@st.cache_data(show_spinner=False)
def get_dist(table_name: str, value_col: str, dim_col: str) -> pd.DataFrame:
    """
    Compute platform by segment distribution for a given dimension.

    Returns columns:
    platform, segment, events, share, platform_label
    """
    df = load_table(table_name)
    if df.empty or value_col not in df.columns or dim_col not in df.columns:
        return pd.DataFrame(columns=["platform", "segment", "events", "share", "platform_label"])

    d = df[["platform", dim_col, value_col]].copy()
    d.rename(columns={dim_col: "segment", value_col: "events"}, inplace=True)

    d["events"] = d["events"].astype(float)
    d = d.groupby(["platform", "segment"], as_index=False)["events"].sum()

    d["platform_total"] = d.groupby("platform")["events"].transform("sum")
    d["share"] = d["events"] / d["platform_total"].replace(0, np.nan)
    d["platform_label"] = d["platform"].map(PLATFORM_LABELS)
    return d


@st.cache_data(show_spinner=False)
def get_benchmark(dim_col: str) -> pd.Series:
    """
    Pooled benchmark distribution across all platforms for a dimension
    using pre alignment data from combined.
    """
    if combined_df.empty or dim_col not in combined_df.columns:
        return pd.Series(dtype=float)

    d = combined_df[[dim_col, "events"]].copy()
    d = d.groupby(dim_col, as_index=False)["events"].sum()
    d[dim_col] = d[dim_col].astype(str)
    seg_totals = d.set_index(dim_col)["events"]
    bench = seg_totals / seg_totals.sum()
    return bench


def consistency_score(dist_df: pd.DataFrame, benchmark: pd.Series) -> float:
    """
    Simple consistency score between platforms and a benchmark.

    1. Pivot to platform by segment matrix of shares.
    2. Compare each platform row to benchmark via L1 distance.
    3. Convert to a 0 to 100 score where higher is better.
    """
    if dist_df.empty or benchmark.empty:
        return float("nan")

    d = dist_df.copy()
    d["segment"] = d["segment"].astype(str)

    mat = d.pivot_table(
        index="platform",
        columns="segment",
        values="share",
        fill_value=0.0,
    )

    target = benchmark.reindex(mat.columns).fillna(0.0).values

    dists = []
    for platform in mat.index:
        p = mat.loc[platform].values
        if p.sum() > 0:
            p = p / p.sum()
        dist = np.abs(p - target).sum()
        dists.append(dist)

    avg_l1 = float(np.mean(dists))
    score = (1.0 - 0.5 * avg_l1) * 100.0
    return max(0.0, min(100.0, score))


def simulate_campaign(post_df: pd.DataFrame,
                      target: pd.Series,
                      total_impressions: int,
                      platform_shares: dict):
    """
    Simulate a campaign using aligned distributions.

    post_df is expected to contain columns:
    platform, segment, share
    """
    if post_df.empty or total_impressions <= 0:
        return pd.DataFrame(), pd.Series(dtype=float), float("nan")

    d = post_df.copy()

    # Normalise platform shares
    total_share = sum(platform_shares.values())
    if total_share <= 0:
        platform_shares = {k: 1.0 / len(platform_shares) for k in platform_shares}
    else:
        platform_shares = {k: v / total_share for k, v in platform_shares.items()}

    d["platform_share"] = d["platform"].map(platform_shares).fillna(0.0)
    d["platform_impressions"] = d["platform_share"] * total_impressions
    d["segment_impressions"] = d["platform_impressions"] * d["share"]

    seg = d.groupby("segment", as_index=False)["segment_impressions"].sum()
    seg["segment"] = seg["segment"].astype(str)
    totals = seg.set_index("segment")["segment_impressions"]

    total = totals.sum()
    if total > 0:
        dist = totals / total
    else:
        dist = totals.copy() * 0.0

    target_vec = target.reindex(dist.index).fillna(0.0)
    distance = float(np.abs(dist - target_vec).sum())
    score = (1.0 - 0.5 * distance) * 100.0
    score = max(0.0, min(100.0, score))
    return seg, dist, score


@st.cache_data(show_spinner=False)
def bootstrap_validation(dim_col: str, n_boot: int = 150) -> pd.DataFrame:
    """
    Bootstrap confidence intervals for segment shares using aligned data.

    Works at segment level and simulates variation with a multinomial draw.
    """
    if aligned_df.empty or dim_col not in aligned_df.columns:
        return pd.DataFrame()

    d = aligned_df[[dim_col, "events_aligned"]].copy()
    d = d.groupby(dim_col, as_index=False)["events_aligned"].sum()
    d.rename(columns={dim_col: "segment", "events_aligned": "events"}, inplace=True)
    d = d[d["events"] > 0]

    if d.empty:
        return pd.DataFrame()

    d["segment"] = d["segment"].astype(str)
    events = d["events"].to_numpy(dtype=float)
    total_events = events.sum()
    if total_events <= 0:
        return pd.DataFrame()

    probs = events / total_events
    segments = d["segment"].tolist()

    rng = np.random.default_rng(seed=42)
    boot_rows = []

    for _ in range(n_boot):
        sample = rng.multinomial(total_events, probs)
        shares = sample / sample.sum()
        boot_rows.append(shares)

    boot_df = pd.DataFrame(boot_rows, columns=segments)

    summary = pd.DataFrame(
        {
            "segment": boot_df.columns,
            "mean_share": boot_df.mean().values,
            "lower_ci": boot_df.quantile(0.025).values,
            "upper_ci": boot_df.quantile(0.975).values,
            "std_share": boot_df.std().values,
        }
    )

    return summary.sort_values("mean_share", ascending=False)


def build_platform_segment_matrix(pre_df: pd.DataFrame, post_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build a matrix for PCA with rows like
    Online Video (Before)
    Online Video (After)

    Columns are segments and the values are share.
    """
    if pre_df.empty or post_df.empty:
        return pd.DataFrame()

    pre = pre_df.copy()
    post = post_df.copy()

    pre["state"] = "Before"
    post["state"] = "After"

    pre["platform_label"] = pre["platform"].map(PLATFORM_LABELS)
    post["platform_label"] = post["platform"].map(PLATFORM_LABELS)

    combined = pd.concat([pre, post], ignore_index=True)
    combined["row_label"] = combined["platform_label"] + " (" + combined["state"] + ")"
    combined["segment"] = combined["segment"].astype(str)

    mat = combined.pivot_table(
        index="row_label",
        columns="segment",
        values="share",
        aggfunc="mean",
        fill_value=0.0,
    )

    if mat.shape[0] < 2 or mat.shape[1] < 2:
        return pd.DataFrame()

    return mat


def run_pca_2d(mat: pd.DataFrame):
    """
    PCA via NumPy SVD.

    Returns a frame with PC1 and PC2 for each row and
    a variance ratio for the first two components.
    """
    if mat.empty:
        return pd.DataFrame(), 0.0

    X = mat.values
    X_centered = X - X.mean(axis=0, keepdims=True)

    _, S, Vt = np.linalg.svd(X_centered, full_matrices=False)
    V_2 = Vt.T[:, :2]
    coords = X_centered @ V_2

    eigenvalues = (S ** 2) / (X.shape[0] - 1)
    total_var = eigenvalues.sum()
    if total_var > 0:
        var_ratio = float(eigenvalues[:2].sum() / total_var)
    else:
        var_ratio = 0.0

    pca_df = pd.DataFrame(coords, index=mat.index, columns=["PC1", "PC2"])
    return pca_df, var_ratio


def create_exec_summary_text(pre_score: float, post_score: float, mix_score) -> str:
    """
    Plain language executive summary.
    """
    lines = []
    lines.append("Audience Harmony – Executive summary")
    lines.append("")
    lines.append(
        f"Age data reliability improved from {pre_score:0.1f} percent before alignment "
        f"to {post_score:0.1f} percent after alignment."
    )
    lines.append(
        "This means the main channels now tell a more consistent story about who the campaign is reaching by age."
    )
    lines.append("")
    if mix_score is not None and not np.isnan(mix_score):
        lines.append(
            f"The most recent simulated mix achieves an audience match score of about {mix_score:0.1f} percent "
            "relative to the benchmark age profile."
        )
        lines.append(
            "Mixes with higher scores are closer to the benchmark shape, while lower scores are more skewed."
        )
        lines.append("")
    lines.append(
        "In broad terms, online video tends to reach younger adults, streaming television strengthens older and "
        "shared viewing, and news or content sites help to balance the overall audience profile."
    )
    lines.append(
        "The tool is best used to define clear channel roles, sense check whether alignment is actually helping, "
        "and test simple mixes against a transparent benchmark audience."
    )
    return "\n".join(lines)


def compute_index_df(dist_df: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    """
    For each platform and segment, compute index vs benchmark.

    index = platform share / benchmark share.
    """
    if dist_df.empty or benchmark.empty:
        return pd.DataFrame()

    d = dist_df.copy()
    d["segment"] = d["segment"].astype(str)
    bench_map = benchmark.to_dict()
    d["benchmark_share"] = d["segment"].map(bench_map).fillna(0.0)
    d = d[d["benchmark_share"] > 0]
    if d.empty:
        return pd.DataFrame()

    d["index"] = d["share"] / d["benchmark_share"]
    return d


def compute_age_roles(age_dist_df: pd.DataFrame, benchmark_age: pd.Series) -> pd.DataFrame:
    """
    Derive simple channel roles based on younger half vs older half of age bands.
    """
    if age_dist_df.empty or benchmark_age.empty:
        return pd.DataFrame()

    d = age_dist_df.copy()
    d["segment"] = d["segment"].astype(str)

    segments_sorted = sorted(d["segment"].unique())
    if len(segments_sorted) < 2:
        return pd.DataFrame()

    half = len(segments_sorted) // 2
    younger_segments = segments_sorted[:half]
    older_segments = segments_sorted[half:]

    bench = benchmark_age.reindex(segments_sorted).fillna(0.0)
    bench_young = bench.loc[younger_segments].sum() if younger_segments else 0.0
    bench_old = bench.loc[older_segments].sum() if older_segments else 0.0

    roles = []
    for p in sorted(d["platform"].unique()):
        shares = d[d["platform"] == p].set_index("segment")["share"].reindex(segments_sorted).fillna(0.0)
        share_young = shares.loc[younger_segments].sum() if younger_segments else 0.0
        share_old = shares.loc[older_segments].sum() if older_segments else 0.0

        youth_index = share_young / bench_young if bench_young > 0 else np.nan
        old_index = share_old / bench_old if bench_old > 0 else np.nan

        if youth_index >= 1.10 and (old_index <= 0.95 or youth_index > old_index):
            role = "Younger leaning"
        elif old_index >= 1.10 and (youth_index <= 0.95 or old_index > youth_index):
            role = "Older leaning"
        else:
            role = "Age balanced"

        roles.append(
            {
                "platform": p,
                "platform_label": PLATFORM_LABELS.get(p, p),
                "role": role,
                "younger_index": youth_index,
                "older_index": old_index,
            }
        )

    return pd.DataFrame(roles)


@st.cache_data(show_spinner=True)
def optimise_mix(post_df: pd.DataFrame, target_age: pd.Series, step: int = 10):
    """
    Coarse search over mixes that sum to one hundred percent to find
    the mix that best matches the benchmark age profile.
    """
    if post_df.empty or target_age.empty:
        return {}, float("nan")

    platforms = sorted(post_df["platform"].unique())
    if not platforms:
        return {}, float("nan")

    pct_values = list(range(0, 101, step))
    best_score = -1.0
    best_mix = None

    for combo in product(pct_values, repeat=len(platforms)):
        if sum(combo) != 100:
            continue

        shares_dict = {platforms[i]: combo[i] / 100.0 for i in range(len(platforms))}
        _, _, score = simulate_campaign(
            post_df[["platform", "segment", "share"]],
            target_age,
            total_impressions=1_000_000,
            platform_shares=shares_dict,
        )

        if np.isnan(score):
            continue

        if score > best_score:
            best_score = score
            best_mix = shares_dict

    if best_mix is None:
        return {}, float("nan")

    best_mix_pct = {k: int(round(v * 100)) for k, v in best_mix.items()}
    return best_mix_pct, best_score


# ======================================================
# TOP LINE METRICS
# ======================================================

age_dim_col = DIM_OPTIONS["Age"]

pre_age_df = get_dist("combined", "events", age_dim_col)
post_age_df = get_dist("combined_aligned", "events_aligned", age_dim_col)
benchmark_age = get_benchmark(age_dim_col)

pre_age_score = consistency_score(pre_age_df, benchmark_age)
post_age_score = consistency_score(post_age_df, benchmark_age)

total_events = float(combined_df["events"].sum()) if "events" in combined_df.columns else 0.0
channels_in_view = pre_age_df["platform"].nunique() if not pre_age_df.empty else 0

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Channels in view", channels_in_view)
with col2:
    st.metric("Events in dataset", f"{int(total_events):,}")
with col3:
    st.metric("Age reliability before alignment", format_percent(pre_age_score))
with col4:
    st.metric(
        "Age reliability after alignment",
        format_percent(post_age_score),
        delta=format_percent(post_age_score - pre_age_score) if not np.isnan(pre_age_score) else None,
    )

st.caption(
    "Reliability summarises how closely each channel matches a pooled benchmark audience by age. "
    "Higher values mean more trustworthy cross channel comparisons."
)

if combined_df.empty:
    st.warning("No data found in table combined. Check that the ETL step has populated the DuckDB file.")
if aligned_df.empty:
    st.warning("No data found in table combined_aligned. Run the alignment step before using aligned views.")


# ======================================================
# SIDEBAR FILTERS
# ======================================================

with st.sidebar:
    st.header("Global filters")

    channel_filter_options = available_platforms(combined_df)
    if channel_filter_options:
        selected_channels_labels = st.multiselect(
            "Channels in focus",
            [PLATFORM_LABELS.get(p, p) for p in channel_filter_options],
            [PLATFORM_LABELS.get(p, p) for p in channel_filter_options],
        )
        inverse_platform_labels = {v: k for k, v in PLATFORM_LABELS.items()}
        selected_platform_codes = [inverse_platform_labels.get(lbl, lbl) for lbl in selected_channels_labels]
    else:
        selected_platform_codes = []

    st.caption(
        "Filters apply to charts and tables on each tab where possible. "
        "Top line metrics always use all available channels."
    )


# ======================================================
# TABS
# ======================================================

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Audience overview",
        "Alignment and consistency",
        "Mix planner",
        "Data quality",
        "Audience similarity",
        "Executive summary",
    ]
)


# ======================================================
# TAB 1 – AUDIENCE OVERVIEW
# ======================================================

with tab1:
    st.header("Audience overview and channel roles")

    st.markdown("#### What this tab is for")
    st.write(
        "This tab answers a simple question. Who does each channel naturally reach before any alignment is applied, "
        "and what role does that suggest for the channel in your plan."
    )

    view_choice = st.selectbox(
        "Breakdown by",
        list(DIM_OPTIONS.keys()),
        index=0,
    )
    dim_col = DIM_OPTIONS[view_choice]

    overview_df = get_dist("combined", "events", dim_col)
    overview_df = apply_channel_filter(overview_df, selected_platform_codes)

    if overview_df.empty:
        st.warning("No audience data found for this view and channel selection.")
    else:
        bench_dim = get_benchmark(dim_col)

        st.markdown("#### Audience share by channel")
        st.write(
            "Within each channel the shares here sum to one hundred percent. "
            "You are looking at shape, not volume. This is the cleanest way to compare audience structures."
        )

        chart_df = overview_df.pivot_table(
            index="segment",
            columns="platform_label",
            values="share",
            aggfunc="mean",
        ).fillna(0.0)
        chart_df_percent = chart_df * 100.0
        st.bar_chart(chart_df_percent)

        st.markdown("#### Table view")
        tmp = overview_df.copy()
        tmp["share_percent"] = tmp["share"] * 100.0
        tmp = tmp[["platform_label", "segment", "events", "share_percent"]]
        tmp = tmp.sort_values(["platform_label", "segment"])
        st.dataframe(tmp, use_container_width=True)
        st.caption(
            "For each channel the share percent column will sum to approximately one hundred across segments. "
            "Events is the raw volume that sits behind those shares."
        )

        st.markdown("#### Index vs benchmark")
        index_df = compute_index_df(overview_df, bench_dim)
        if index_df.empty:
            st.info("Cannot compute index for this view against the benchmark.")
        else:
            idx_pivot = index_df.pivot_table(
                index="segment",
                columns="platform_label",
                values="index",
                aggfunc="mean",
            )
            idx_display = idx_pivot * 100.0
            st.dataframe(idx_display.round(1), use_container_width=True)
            st.caption(
                "An index of one hundred means the channel is on the pooled benchmark for that segment. "
                "Values above one hundred mean the segment is over represented, values below one hundred mean it is under represented."
            )

        if view_choice == "Age":
            st.markdown("#### Channel roles by age")
            age_roles_df = compute_age_roles(
                apply_channel_filter(pre_age_df, selected_platform_codes),
                benchmark_age,
            )
            if age_roles_df.empty:
                st.info("Not enough age information to derive channel roles.")
            else:
                roles_disp = age_roles_df.copy()
                roles_disp["younger_index"] = roles_disp["younger_index"] * 100.0
                roles_disp["older_index"] = roles_disp["older_index"] * 100.0
                roles_disp.rename(
                    columns={
                        "platform_label": "Channel",
                        "role": "Suggested role",
                        "younger_index": "Younger index (100 = benchmark)",
                        "older_index": "Older index (100 = benchmark)",
                    },
                    inplace=True,
                )
                st.dataframe(
                    roles_disp[["Channel", "Suggested role", "Younger index (100 = benchmark)", "Older index (100 = benchmark)"]],
                    use_container_width=True,
                )
                st.caption(
                    "Roles compare the younger half of age bands to the older half versus the benchmark. "
                    "Use these role labels directly in your media plan or deck."
                )

    st.markdown("### How to use this tab")
    st.write(
        "Start here when you are building a channel story. The chart tells you, at a glance, "
        "which segments each channel leans into. The index table quantifies that story."
    )
    st.write(
        "For example, a channel that indexes at one hundred and twenty for young adults is a natural lead channel "
        "for youth briefs. A channel that is close to one hundred in every band is more of a balancing channel."
    )
    st.write(
        "The age roles summary is designed to be copy pasted into a planning document. It turns the underlying numbers "
        "into simple statements about younger leaning, older leaning, or balanced channels."
    )


# ======================================================
# TAB 2 – ALIGNMENT AND CONSISTENCY
# ======================================================

with tab2:
    st.header("Alignment and consistency")

    st.markdown("#### What this tab is for")
    st.write(
        "This tab checks whether the alignment step is actually helping or hurting, view by view. "
        "It looks at how far each channel deviates from the benchmark both before and after alignment."
    )

    impact_dim_choice = st.selectbox(
        "Focus on",
        list(DIM_OPTIONS.keys()),
        index=0,
        key="impact_dim",
    )
    impact_dim_col = DIM_OPTIONS[impact_dim_choice]

    pre_dim_df = get_dist("combined", "events", impact_dim_col)
    post_dim_df = get_dist("combined_aligned", "events_aligned", impact_dim_col)

    pre_dim_df = apply_channel_filter(pre_dim_df, selected_platform_codes)
    post_dim_df = apply_channel_filter(post_dim_df, selected_platform_codes)

    bench_dim = get_benchmark(impact_dim_col)

    pre_score_dim = consistency_score(pre_dim_df, bench_dim)
    post_score_dim = consistency_score(post_dim_df, bench_dim)
    delta_dim = post_score_dim - pre_score_dim if not np.isnan(pre_score_dim) else float("nan")

    c1, c2 = st.columns(2)
    with c1:
        st.metric("Before alignment", format_percent(pre_score_dim))
    with c2:
        st.metric(
            "After alignment",
            format_percent(post_score_dim),
            delta=format_percent(delta_dim) if not np.isnan(delta_dim) else None,
        )

    if not np.isnan(delta_dim) and delta_dim < 0:
        st.error(
            "Alignment reduces consistency for this view "
            f"(change of {format_percent(delta_dim)}). "
            "Treat the aligned distribution for this view with caution. The raw view may be more trustworthy."
        )
    else:
        st.write(
            "Positive change means alignment has brought channels closer to a shared benchmark for this view. "
            "Flat change means little effect. Negative change signals that alignment is not helping here."
        )

    st.markdown("#### Before and after distributions")

    if pre_dim_df.empty or post_dim_df.empty:
        st.warning("Need both combined and combined_aligned data for this view.")
    else:
        pre_pivot = pre_dim_df.pivot_table(
            index="segment",
            columns="platform_label",
            values="share",
            aggfunc="mean",
        ).fillna(0.0)
        post_pivot = post_dim_df.pivot_table(
            index="segment",
            columns="platform_label",
            values="share",
            aggfunc="mean",
        ).fillna(0.0)

        pre_pivot_percent = pre_pivot * 100.0
        post_pivot_percent = post_pivot * 100.0

        col_a, col_b = st.columns(2)
        with col_a:
            st.caption("Before alignment")
            st.bar_chart(pre_pivot_percent)
        with col_b:
            st.caption("After alignment")
            st.bar_chart(post_pivot_percent)

        st.caption(
            "Bars show the internal shape of each channel for this view. Alignment aims to remove unwanted differences "
            "when platforms should be telling a similar story."
        )

    st.markdown("#### Summary across all views")

    rows = []
    for label, col in DIM_OPTIONS.items():
        pre_df_all = get_dist("combined", "events", col)
        post_df_all = get_dist("combined_aligned", "events_aligned", col)
        pre_df_all = apply_channel_filter(pre_df_all, selected_platform_codes)
        post_df_all = apply_channel_filter(post_df_all, selected_platform_codes)
        bench_all = get_benchmark(col)
        pre_s = consistency_score(pre_df_all, bench_all)
        post_s = consistency_score(post_df_all, bench_all)
        diff_s = post_s - pre_s if not np.isnan(pre_s) else float("nan")
        rows.append(
            {
                "View": label,
                "Before alignment": pre_s,
                "After alignment": post_s,
                "Change": diff_s,
            }
        )

    summary_df = pd.DataFrame(rows)
    if not summary_df.empty:
        disp = summary_df.copy()
        disp["Before alignment"] = disp["Before alignment"].apply(format_percent)
        disp["After alignment"] = disp["After alignment"].apply(format_percent)
        disp["Change"] = disp["Change"].apply(format_percent)
        st.dataframe(disp, use_container_width=True)
        st.caption(
            "This is the quick health check. You can see at a glance which views clearly benefit from alignment, "
            "and which ones move backwards."
        )

    st.markdown("### How to use this tab")
    st.write(
        "Use this tab to decide when it is safe to lean on aligned numbers. "
        "Views with solid positive change can be treated as cleaned up versions of the raw distributions."
    )
    st.write(
        "If a view shows negative change, like a gender alignment that drops reliability by a few points, "
        "you have an honest signal that the alignment rules for that view are not helping. "
        "In that case use the raw view in your planning story or revisit the alignment logic."
    )


# ======================================================
# TAB 3 – MIX PLANNER
# ======================================================

with tab3:
    st.header("Mix planner")

    st.markdown("#### What this tab is for")
    st.write(
        "This tab lets you answer two questions. "
        "First, what age profile do I get from a given mix. "
        "Second, what simple mix gets me closest to the benchmark age profile."
    )

    if post_age_df.empty:
        st.warning("No aligned age data available for planning.")
    else:
        post_age_filtered = apply_channel_filter(post_age_df, selected_platform_codes)
        if post_age_filtered.empty:
            st.warning("No aligned age data available for the selected channels.")
        else:
            total_imps = st.slider(
                "Total campaign impressions",
                min_value=100_000,
                max_value=10_000_000,
                value=1_000_000,
                step=100_000,
            )

            st.markdown("#### Manual media mix by channel")

            platforms = sorted(post_age_filtered["platform"].unique())
            platform_shares = {}
            default_share = 100 // max(1, len(platforms)) if platforms else 0

            share_cols = st.columns(len(platforms)) if platforms else []
            for idx, p in enumerate(platforms):
                label = PLATFORM_LABELS.get(p, p)
                with share_cols[idx]:
                    platform_shares[p] = st.slider(
                        label,
                        min_value=0,
                        max_value=100,
                        value=default_share,
                    )

            mix_total = sum(platform_shares.values())
            st.caption(
                f"Current sliders sum to {mix_total} percent. "
                "For the calculation these values are converted to proportions that sum to one."
            )

            target_age = benchmark_age.copy()

            seg, dist, mix_score = simulate_campaign(
                post_age_filtered[["platform", "segment", "share"]],
                target_age,
                total_impressions=total_imps,
                platform_shares={k: v / 100.0 for k, v in platform_shares.items()},
            )

            st.markdown("#### Resulting age profile")

            if seg.empty:
                st.info("Set at least one channel share above zero to see a simulated audience.")
            else:
                total_planned = int(seg["segment_impressions"].sum())
                chart_df = seg.set_index("segment")["segment_impressions"]
                st.bar_chart(chart_df)

                st.caption(f"Total planned impressions across all age bands: {total_planned:,}")

                st.markdown("#### Match to benchmark age profile")
                st.metric("Audience match score", format_percent(mix_score))
                st.write(
                    "This compares your simulated campaign age shape to the pooled benchmark. "
                    "Higher scores mean your mix is closer to that benchmark shape. "
                    "Lower scores mean a more skewed or specialised audience."
                )

                st.session_state["last_mix_score"] = float(mix_score)

            st.markdown("---")
            st.markdown("#### Suggested mix that matches benchmark")

            if st.button("Suggest mix in ten percent steps"):
                with st.spinner("Searching over simple mixes"):
                    best_mix_pct, best_score = optimise_mix(post_age_filtered, benchmark_age, step=10)

                if not best_mix_pct:
                    st.info("Could not find a meaningful suggested mix for the selected channels.")
                else:
                    rec_rows = []
                    for p in platforms:
                        rec_rows.append(
                            {
                                "Channel": PLATFORM_LABELS.get(p, p),
                                "Suggested share (percent)": best_mix_pct.get(p, 0),
                            }
                        )
                    rec_df = pd.DataFrame(rec_rows)
                    st.dataframe(rec_df, use_container_width=True)

                    st.metric("Suggested mix audience match score", format_percent(best_score))
                    st.caption(
                        "These are coarse but practical starting values. "
                        "They show you what the mix would look like if you optimised only for age shape, "
                        "ignoring price, supply, or creative fit."
                    )

    st.markdown("### How to use this tab")
    st.write(
        "Use the manual sliders to reflect a proposed or live plan and check whether the resulting age profile "
        "feels right for the brief. The match score gives you a single figure to compare variants."
    )
    st.write(
        "Use the suggested mix as a reference point. It answers the question. "
        "If all I cared about was matching the benchmark age profile, how would I split budget across channels."
    )


# ======================================================
# TAB 4 – DATA QUALITY
# ======================================================

with tab4:
    st.header("Data quality and stability")

    st.markdown("#### What this tab is for")
    st.write(
        "This tab tells you how stable the audience splits are. "
        "It uses bootstrap resampling to show how much each segment share might move around if you resampled the same data."
    )

    if aligned_df.empty:
        st.warning("No aligned data available for validation. Run the alignment step first.")
    else:
        val_dim_choice = st.selectbox(
            "Validate which view",
            list(DIM_OPTIONS.keys()),
            index=0,
        )
        val_dim_col = DIM_OPTIONS[val_dim_choice]

        n_boot = st.slider(
            "Bootstrap runs",
            min_value=50,
            max_value=500,
            value=150,
            step=50,
        )

        with st.spinner("Calculating bootstrap intervals"):
            summary = bootstrap_validation(val_dim_col, n_boot=n_boot)

        if summary.empty:
            st.info("Could not compute validation for this dimension.")
        else:
            disp = summary.copy()
            disp["mean_share"] *= 100.0
            disp["lower_ci"] *= 100.0
            disp["upper_ci"] *= 100.0
            disp["std_share"] *= 100.0

            st.markdown("#### Bootstrap confidence ranges")
            st.dataframe(
                disp[["segment", "mean_share", "lower_ci", "upper_ci", "std_share"]],
                use_container_width=True,
            )
            st.caption(
                "Mean share is the typical share across bootstrap runs. "
                "The lower and upper values form a ninety five percent confidence range. "
                "Std share is the standard deviation of the share across runs."
            )

            fig, ax = plt.subplots()
            ax.bar(disp["segment"], disp["mean_share"])
            ax.errorbar(
                disp["segment"],
                disp["mean_share"],
                yerr=[
                    disp["mean_share"] - disp["lower_ci"],
                    disp["upper_ci"] - disp["mean_share"],
                ],
                fmt="none",
                ecolor="black",
                capsize=4,
            )
            ax.set_ylabel("Share of impressions (percent)")
            ax.set_title("Average share with bootstrap confidence intervals")
            plt.xticks(rotation=45, ha="right")
            st.pyplot(fig)

            avg_std = float(disp["std_share"].mean())
            stability_index = (1.0 - min(0.5, avg_std / 10.0)) * 100.0

            st.markdown("#### Stability index")
            st.metric("Stability", format_percent(stability_index))
            st.write(
                "Higher stability means the audience splits do not move much when resampled. "
                "Lower stability means the estimates are noisy and you should lean on broad patterns rather than micro optimisation."
            )

    st.markdown("### How to use this tab")
    st.write(
        "Before using a view to drive fine tuning decisions, check its stability. "
        "If confidence ranges are tight and the stability index is high, you can trust small differences between segments."
    )
    st.write(
        "If ranges are wide and stability is low, treat the view as directional only. "
        "It is there to support a broad narrative, not to justify small surgical budget moves."
    )


# ======================================================
# TAB 5 – AUDIENCE SIMILARITY
# ======================================================

with tab5:
    st.header("Audience similarity map")

    st.markdown("#### What this tab is for")
    st.write(
        "This tab compresses the platform by segment distributions into two dimensions so that you can see "
        "which channel states behave similarly and which ones are genuinely different."
    )

    pca_dim_choice = st.selectbox(
        "Base similarity on",
        list(DIM_OPTIONS.keys()),
        index=0,
        key="pca_dim",
    )
    pca_dim_col = DIM_OPTIONS[pca_dim_choice]

    pre_pca_df = get_dist("combined", "events", pca_dim_col)
    post_pca_df = get_dist("combined_aligned", "events_aligned", pca_dim_col)

    pre_pca_df = apply_channel_filter(pre_pca_df, selected_platform_codes)
    post_pca_df = apply_channel_filter(post_pca_df, selected_platform_codes)

    if pre_pca_df.empty or post_pca_df.empty:
        st.warning("Need both pre and post alignment data for the selected channels.")
    else:
        mat = build_platform_segment_matrix(pre_pca_df, post_pca_df)

        if mat.empty:
            st.info("Could not construct a rich enough matrix for PCA.")
        else:
            pca_coords, var_ratio = run_pca_2d(mat)

            fig, ax = plt.subplots()
            xs = pca_coords["PC1"].values
            ys = pca_coords["PC2"].values

            ax.scatter(xs, ys)
            for label, x, y in zip(pca_coords.index, xs, ys):
                ax.text(x, y, label, fontsize=9, ha="center", va="bottom")

            ax.set_xlabel("Principal component 1")
            ax.set_ylabel("Principal component 2")
            ax.set_title("Channels before and after alignment in audience space")
            st.pyplot(fig)

            st.caption(
                f"The first two components capture about {var_ratio * 100:0.1f} percent "
                "of the variation in audience structure for this view."
            )

            st.write(
                "Points that sit close together have similar audience structures. "
                "Points that are far apart behave differently. "
                "If the after points cluster more tightly than the before points, alignment has pulled the channels closer together."
            )

    st.markdown("### How to use this tab")
    st.write(
        "Use this view when you are thinking about substitution or complementarity. "
        "Channels that sit in the same part of the map are candidates to swap or group."
    )
    st.write(
        "If alignment works well, you should see the after points for the main channels cluster together, "
        "meaning they now tell a more consistent audience story for that view."
    )


# ======================================================
# TAB 6 – EXECUTIVE SUMMARY
# ======================================================

with tab6:
    st.header("Executive summary")

    st.markdown("#### What this tab is for")
    st.write(
        "This tab gives you ready to use text that summarises the core outcomes. "
        "It is written for non technical stakeholders and is safe to paste into a status note or slide."
    )

    if np.isnan(pre_age_score) or np.isnan(post_age_score):
        st.warning("Cannot build a summary without age based reliability scores.")
    else:
        last_mix_score = st.session_state.get("last_mix_score", None)
        mix_score_for_summary = last_mix_score if isinstance(last_mix_score, float) else None

        summary_text = create_exec_summary_text(
            pre_age_score,
            post_age_score,
            mix_score=mix_score_for_summary,
        )

        st.subheader("On screen summary")
        st.text(summary_text)

        st.subheader("Download")
        st.download_button(
            "Download as text file",
            summary_text,
            file_name="audience_harmony_summary.txt",
            mime="text/plain",
        )

    st.markdown("### How to use this tab")
    st.write(
        "Refresh this tab after you have settled on a mix and checked alignment health. "
        "Use the text as the backbone of the narrative in your client email or deck."
    )
    st.write(
        "If needed you can layer channel specific role statements from the Audience overview tab "
        "on top of this high level summary."
    )
