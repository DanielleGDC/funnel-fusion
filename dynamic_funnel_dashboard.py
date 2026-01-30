import streamlit as st
import pandas as pd
import duckdb
import io
import plotly.graph_objects as go
import re

st.set_page_config(layout="wide")
st.title("Internal Link Analysis")


def get_duckdb():
    """
    Returns a session-specific DuckDB connection (in-memory).
    Stored under st.session_state so each user/tab has its own.
    """
    if "duckdb_conn" not in st.session_state:
        conn = duckdb.connect(database=":memory:")
        st.session_state.duckdb_conn = conn
    return st.session_state.duckdb_conn


def load_tables(pages_df: pd.DataFrame, anchors_df: pd.DataFrame):
    """
    Given two Pandas DataFrames (pages_df, anchors_df),
    drop old tables (if any) and create new ones in this session's DuckDB.
    """
    con = get_duckdb()

    # Drop existing tables if they were created in a previous upload
    try:
        con.execute("DROP TABLE IF EXISTS pages;")
        con.execute("DROP TABLE IF EXISTS anchors;")
    except duckdb.Error:
        pass

    # Register pages_df as a DuckDB view/table
    con.register("pages_view", pages_df)
    con.execute("CREATE TABLE pages AS SELECT * FROM pages_view")

    # Register anchors_df as a DuckDB view/table
    con.register("anchors_view", anchors_df)
    con.execute("CREATE TABLE anchors AS SELECT * FROM anchors_view")

    return con


def to_sql_str_list(items):
    """
    Safely convert a non-empty Python list of strings/numbers
    into a parenthesized, single-quoted SQL list:
      ["US","CA"] -> "('US','CA')"
    Caller must ensure `items` is not empty.
    """
    escaped = ["'" + str(i).replace("'", "''") + "'" for i in items]
    return "(" + ", ".join(escaped) + ")"


GENERIC_ANCHORS = {
    "click here",
    "learn more",
    "read more",
    "more",
    "here",
    "this",
    "link",
    "visit",
    "see more",
    "view more",
    "details",
    "page",
    "website",
    "article",
    "post",
    "blog",
    "product",
    "solution",
    "case study",
    "guide",
    "resources",
}

STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "from",
    "that",
    "this",
    "your",
    "you",
    "our",
    "are",
    "was",
    "were",
    "into",
    "about",
    "over",
    "under",
    "how",
    "what",
    "when",
    "where",
    "why",
    "who",
    "will",
    "can",
    "all",
    "any",
    "not",
}


def normalize_anchor_text(text):
    if pd.isna(text):
        return ""
    return str(text).strip().lower()


def extract_topic_keywords(topic, extra_terms):
    tokens = re.split(r"[^a-z0-9]+", str(topic).lower())
    base = {token for token in tokens if len(token) >= 3 and token not in STOPWORDS}
    return sorted(base | set(extra_terms))


def build_keyword_map(pages_df, extra_terms):
    if pages_df.empty or "URL" not in pages_df.columns:
        return {}
    pages_unique = pages_df[["URL"] + (["Topic"] if "Topic" in pages_df.columns else [])]
    pages_unique = pages_unique.drop_duplicates("URL")
    keyword_map = {}
    for _, row in pages_unique.iterrows():
        keyword_map[row["URL"]] = extract_topic_keywords(row.get("Topic", ""), extra_terms)
    return keyword_map


def flag_anchor_mismatches(anchors_df, keyword_map):
    if anchors_df.empty or "ToURL" not in anchors_df.columns:
        return pd.DataFrame()
    mismatch_df = anchors_df.copy()
    mismatch_df["AnchorNorm"] = mismatch_df["Anchor Text"].apply(normalize_anchor_text)
    mismatch_df["ExpectedKeywords"] = mismatch_df["ToURL"].map(keyword_map)
    mismatch_df["HasKeywords"] = mismatch_df["ExpectedKeywords"].apply(bool)
    mismatch_df["MatchesKeyword"] = False

    for url, idx in mismatch_df.groupby("ToURL").groups.items():
        expected = keyword_map.get(url, [])
        if expected:
            pattern = r"\b(" + "|".join(map(re.escape, expected)) + r")\b"
            mismatch_df.loc[idx, "MatchesKeyword"] = mismatch_df.loc[
                idx, "AnchorNorm"
            ].str.contains(pattern, regex=True)

    mismatch_df["MismatchReason"] = ""
    missing_mask = mismatch_df["AnchorNorm"] == ""
    mismatch_df.loc[missing_mask, "MismatchReason"] = "Missing anchor text"

    generic_mask = mismatch_df["AnchorNorm"].isin(GENERIC_ANCHORS) & ~missing_mask
    mismatch_df.loc[generic_mask, "MismatchReason"] = "Generic anchor"

    off_topic_mask = (
        mismatch_df["HasKeywords"]
        & ~mismatch_df["MatchesKeyword"]
        & ~missing_mask
        & ~generic_mask
    )
    mismatch_df.loc[off_topic_mask, "MismatchReason"] = "No topic keyword match"
    mismatch_df["IsMismatch"] = mismatch_df["MismatchReason"] != ""
    return mismatch_df


def summarize_mismatches(mismatch_df, pages_df):
    if mismatch_df.empty:
        return pd.DataFrame()
    summary = (
        mismatch_df.groupby("ToURL")
        .agg(
            TotalInbound=("AnchorNorm", "size"),
            FlaggedAnchors=("IsMismatch", "sum"),
            GenericOrMissing=(
                "MismatchReason",
                lambda s: s.isin(["Missing anchor text", "Generic anchor"]).sum(),
            ),
            OffTopic=(
                "MismatchReason",
                lambda s: (s == "No topic keyword match").sum(),
            ),
        )
        .reset_index()
        .rename(columns={"ToURL": "URL"})
    )
    summary["FlaggedRate"] = summary["FlaggedAnchors"] / summary["TotalInbound"]

    meta_cols = ["URL"]
    for col in ["Funnel", "Topic", "Geo"]:
        if col in pages_df.columns:
            meta_cols.append(col)
    pages_meta = pages_df[meta_cols].drop_duplicates("URL")
    return pages_meta.merge(summary, on="URL", how="right")


def build_anchor_density_table(anchors_df, selected_url):
    if anchors_df.empty:
        return pd.DataFrame()
    subset = anchors_df[anchors_df["ToURL"] == selected_url].copy()
    if subset.empty:
        return pd.DataFrame()
    subset["Anchor Display"] = subset["Anchor Text"].apply(
        lambda text: text if pd.notna(text) and str(text).strip() != "" else "(blank)"
    )
    density_df = (
        subset.groupby("Anchor Display")
        .size()
        .reset_index(name="Count")
        .sort_values("Count", ascending=False, kind="mergesort")
    )
    total = density_df["Count"].sum()
    density_df["Density"] = density_df["Count"] / total
    density_df["Density"] = density_df["Density"].map(lambda x: f"{x:.1%}")
    return density_df.rename(columns={"Anchor Display": "Anchor Text"})


# ---------------- Upload Interface ----------------
pages_file = st.sidebar.file_uploader("Upload Classification CSV", type="csv")
anchors_file = st.sidebar.file_uploader("Upload Inlinks CSV", type="csv")


#
# If both files are uploaded, read them and register in DuckDB.
#
if pages_file and anchors_file:
    # 1) Read each CSV into a Pandas DataFrame
    try:
        pages_df_raw = pd.read_csv(io.StringIO(pages_file.read().decode("utf-8")))
    except Exception as e:
        st.error(f"❌ Failed to read pages CSV: {e}")
        st.stop()

    try:
        text = anchors_file.read().decode("utf-8", errors="replace")
        anchors_df_raw = pd.read_csv(io.StringIO(text))
    except Exception as e:
        st.error(f"❌ Failed to read anchors CSV: {e}")
        st.stop()

    # 2) Load (or reload) those DataFrames into this session’s DuckDB
    con = load_tables(pages_df_raw, anchors_df_raw)

    # 3) Build filter picklists from DuckDB *once* (we'll reuse them in the form)
    try:
        funnel_tuples = con.execute(
            "SELECT DISTINCT Funnel FROM pages WHERE Funnel IS NOT NULL"
        ).fetchall()
        funnel_list = sorted([row[0] for row in funnel_tuples])
    except Exception as e:
        st.error(f"❌ Error querying ‘Funnel’ from pages table: {e}")
        st.stop()

    try:
        geo_tuples = con.execute(
            "SELECT DISTINCT Geo FROM pages WHERE Geo IS NOT NULL"
        ).fetchall()
        geo_list = sorted([row[0] for row in geo_tuples])
    except Exception as e:
        st.error(f"❌ Error querying ‘Geo’ from pages table: {e}")
        st.stop()

    try:
        position_tuples = con.execute(
            "SELECT DISTINCT \"Link Position\" FROM anchors WHERE \"Link Position\" IS NOT NULL"
        ).fetchall()
        position_list = sorted([row[0] for row in position_tuples])
    except Exception as e:
        st.error(f"❌ Error querying ‘Link Position’ from anchors table: {e}")
        st.stop()

    #
    # 4) SIDEBAR FORM: wrap all three filters in a form so that 
    #    the app only re-runs filtering once “Apply Filters” is clicked.
    #
    with st.sidebar.form(key="filter_form"):
        selected_funnels = st.multiselect(
            "Funnel Stage(s)",
            funnel_list,
            default=st.session_state.get("selected_funnels", funnel_list),
        )
        selected_geos = st.multiselect(
            "Geo(s)",
            geo_list,
            default=st.session_state.get("selected_geos", geo_list),
        )
        selected_positions = st.multiselect(
            "Link Position(s)",
            position_list,
            default=st.session_state.get("selected_positions", position_list),
        )

        # A submit button: until clicked, other parts of this app won’t re-run.
        apply = st.form_submit_button(label="Apply Filters")

        # Once “Apply Filters” is clicked, stash these selections in session_state:
        if apply:
            st.session_state["selected_funnels"] = selected_funnels
            st.session_state["selected_geos"] = selected_geos
            st.session_state["selected_positions"] = selected_positions

    # If the user has never clicked “Apply Filters” yet, fall back to all-selected:
    if "selected_funnels" not in st.session_state:
        st.session_state["selected_funnels"] = funnel_list
    if "selected_geos" not in st.session_state:
        st.session_state["selected_geos"] = geo_list
    if "selected_positions" not in st.session_state:
        st.session_state["selected_positions"] = position_list

    # Use the st.session_state values for the actual filtering logic:
    selected_funnels = st.session_state["selected_funnels"]
    selected_geos = st.session_state["selected_geos"]
    selected_positions = st.session_state["selected_positions"]

    #
    # 5) APPLY FILTERS: exactly as before, but driven by session_state
    #
    if not selected_funnels or not selected_geos:
        # If either Funnel or Geo is completely deselected, force empty DataFrames
        pages_df = pd.DataFrame(columns=["URL", "Funnel", "Topic", "Geo"])
        anchors_df = pd.DataFrame(
            columns=["FromURL", "ToURL", "Anchor Text", "Link Position"]
        )
    else:
        pages_sql = f"""
            SELECT
                *,
                LOWER(RTRIM(Address, '/')) AS URL
            FROM pages
            WHERE Funnel IN {to_sql_str_list(selected_funnels)}
              AND Geo    IN {to_sql_str_list(selected_geos)}
        """
        try:
            pages_df = con.execute(pages_sql).fetchdf()
        except Exception as e:
            st.error(f"❌ Error running pages filter SQL: {e}")
            st.stop()

        if not selected_positions:
            anchors_df = pd.DataFrame(
                columns=["FromURL", "ToURL", "Anchor Text", "Link Position"]
            )
        else:
            anchors_sql = f"""
                SELECT
                    *,
                    LOWER(RTRIM(Source, '/'))      AS FromURL,
                    LOWER(RTRIM(Destination, '/')) AS ToURL,
                    Anchor                         AS "Anchor Text"
                FROM anchors
                WHERE "Link Position" IN {to_sql_str_list(selected_positions)}
            """
            try:
                anchors_df = con.execute(anchors_sql).fetchdf()
            except Exception as e:
                st.error(f"❌ Error running anchors filter SQL: {e}")
                st.stop()

    #
    # 6) MAIN UI TABS (only two: Gap Analysis & Funnel Flow)
    #
    tabs = st.tabs(["🔍 Link Gap Analysis", "📊 Funnel Flow"])

    # -------------- Tab 1: Link Gap Analysis --------------
    with tabs[0]:
        if pages_df.empty:
            st.warning("No pages to display (check your Funnel/Geo selections).")
        else:
            inbound_counts = (
                anchors_df.groupby("ToURL")["Anchor Text"]
                .count()
                .reset_index(name="InboundLinks")
            )
            gap_df = pages_df.merge(
                inbound_counts, left_on="URL", right_on="ToURL", how="left"
            )
            gap_df["InboundLinks"] = gap_df["InboundLinks"].fillna(0).astype(int)

            band_bins = [-1, 0, 5, 10, 20, 40, float("inf")]
            band_labels = ["0", "1-5", "6-10", "11-20", "21-40", "41+"]
            gap_df["Link Band"] = pd.cut(
                gap_df["InboundLinks"], bins=band_bins, labels=band_labels
            )

            max_links = int(gap_df["InboundLinks"].max()) if not gap_df.empty else 0
            threshold = st.slider("Maximum Inbound Links", 0, max_links, max_links)

            filtered = gap_df[
                gap_df["InboundLinks"] <= threshold
            ][["URL", "Funnel", "Topic", "Geo", "InboundLinks", "Link Band"]]

            band_colors = {
                "1-5": "#fff3bf",
                "6-10": "#ffd8a8",
                "11-20": "#ffc9c9",
                "21-40": "#ffb4b4",
            }

            def highlight_link_band(row):
                color = band_colors.get(row["Link Band"], "")
                if color:
                    return [f"background-color: {color}"] * len(row)
                return [""] * len(row)

            st.caption(
                "Highlight bands: 1-5 (light yellow), 6-10 (light orange), "
                "11-20 (light red), 21-40 (red)."
            )
            st.dataframe(
                filtered.style.apply(highlight_link_band, axis=1),
                use_container_width=True,
            )
            st.download_button(
                "📥 Download Gap Results",
                filtered.to_csv(index=False),
                file_name="gap_analysis.csv",
            )

            mismatch_df = pd.DataFrame()

            with st.expander("⚠️ Potentially Wrong Anchors (heuristic)"):
                st.caption(
                    "Flags anchors that are missing, generic, or do not match "
                    "Topic keywords for the target page."
                )
                extra_terms_raw = st.text_input(
                    "Additional expected keywords (comma-separated)",
                    value="",
                    help=(
                        "Use this to add brand or product terms that should count "
                        "as relevant anchors."
                    ),
                )
                min_links = st.number_input(
                    "Minimum inbound links",
                    min_value=1,
                    value=3,
                    step=1,
                )
                min_rate = st.slider(
                    "Minimum flagged rate",
                    min_value=0.0,
                    max_value=1.0,
                    value=0.5,
                    step=0.05,
                    format="%.0f%%",
                )

                extra_terms = [
                    term.strip().lower()
                    for term in extra_terms_raw.split(",")
                    if term.strip()
                ]
                keyword_map = build_keyword_map(pages_df, extra_terms)
                mismatch_df = flag_anchor_mismatches(anchors_df, keyword_map)
                mismatch_summary = summarize_mismatches(mismatch_df, pages_df)

                if mismatch_summary.empty:
                    st.write("No anchors available to evaluate.")
                else:
                    flagged_pages = mismatch_summary[
                        (mismatch_summary["TotalInbound"] >= min_links)
                        & (mismatch_summary["FlaggedRate"] >= min_rate)
                    ].sort_values(
                        ["FlaggedRate", "TotalInbound"], ascending=[False, False]
                    )

                    if flagged_pages.empty:
                        st.write("No pages met the current thresholds.")
                    else:
                        display_cols = [
                            "URL",
                            "Funnel",
                            "Topic",
                            "Geo",
                            "TotalInbound",
                            "FlaggedAnchors",
                            "FlaggedRate",
                            "GenericOrMissing",
                            "OffTopic",
                        ]
                        display_df = flagged_pages.copy()
                        display_df["FlaggedRate"] = display_df["FlaggedRate"].map(
                            lambda x: f"{x:.1%}"
                        )
                        display_cols = [
                            col for col in display_cols if col in display_df.columns
                        ]
                        st.dataframe(
                            display_df[display_cols], use_container_width=True
                        )
                        st.download_button(
                            "📥 Download Flagged Anchor Summary",
                            flagged_pages.to_csv(index=False),
                            file_name="flagged_anchor_summary.csv",
                        )

            if not filtered.empty:
                st.subheader("🔗 Inbound Link Details")
                selected_url = st.selectbox(
                    "Select a URL to view who links to it:",
                    options=filtered["URL"].tolist(),
                )
                if selected_url:
                    link_details = anchors_df[
                        anchors_df["ToURL"] == selected_url
                    ][["FromURL", "Anchor Text", "Link Position"]]
                    st.write(f"Inbound links pointing to `{selected_url}`:")
                    st.dataframe(link_details)

                    st.subheader("📌 Anchor Density (percent of inbound anchors)")
                    density_df = build_anchor_density_table(
                        anchors_df, selected_url
                    )
                    if density_df.empty:
                        st.write("No anchors available to summarize.")
                    else:
                        st.dataframe(density_df, use_container_width=True)
                        st.download_button(
                            "📥 Download Anchor Density",
                            density_df.to_csv(index=False),
                            file_name="anchor_density.csv",
                        )

                    if not mismatch_df.empty:
                        flagged_for_page = mismatch_df[
                            (mismatch_df["ToURL"] == selected_url)
                            & (mismatch_df["IsMismatch"])
                        ][
                            [
                                "FromURL",
                                "Anchor Text",
                                "Link Position",
                                "MismatchReason",
                            ]
                        ]
                        st.subheader("⚠️ Potentially Wrong Anchors for This Page")
                        if flagged_for_page.empty:
                            st.write(
                                "No anchors were flagged for this page using the "
                                "current heuristic."
                            )
                        else:
                            st.dataframe(
                                flagged_for_page, use_container_width=True
                            )
                            st.download_button(
                                "📥 Download Flagged Anchors",
                                flagged_for_page.to_csv(index=False),
                                file_name="flagged_anchors.csv",
                            )

    # -------------- Tab 2: Funnel Flow Sankey --------------
    with tabs[1]:
        if pages_df.empty or anchors_df.empty:
            st.warning("Not enough data to build a Sankey (check your filters).")
        else:
            merged = anchors_df.merge(
                pages_df[["URL", "Funnel"]],
                left_on="FromURL", right_on="URL", how="left"
            ).rename(columns={"Funnel": "From_Funnel"}).drop(columns=["URL"])

            merged = merged.merge(
                pages_df[["URL", "Funnel"]],
                left_on="ToURL", right_on="URL", how="left"
            ).rename(columns={"Funnel": "To_Funnel"}).drop(columns=["URL"])

            sankey_df = (
                merged.groupby(["From_Funnel", "To_Funnel"])
                .size()
                .reset_index(name="Count")
            )

            all_labels = list(
                set(sankey_df["From_Funnel"].dropna())
                | set(sankey_df["To_Funnel"].dropna())
            )

            label_set = [f for f in funnel_list if f in all_labels]
            if not label_set:
                label_set = sorted(all_labels)

            label_map = {label: i for i, label in enumerate(label_set)}

            sankey_df = sankey_df[
                sankey_df["From_Funnel"].isin(label_map)
                & sankey_df["To_Funnel"].isin(label_map)
            ]

            fig = go.Figure(
                data=[go.Sankey(
                    node=dict(label=label_set, pad=20, thickness=20),
                    link=dict(
                        source=sankey_df["From_Funnel"].map(label_map),
                        target=sankey_df["To_Funnel"].map(label_map),
                        value=sankey_df["Count"],
                    ),
                )]
            )
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("🔢 Funnel Link Transitions Table")
            st.dataframe(sankey_df)
            st.download_button(
                "📥 Download Sankey Table",
                sankey_df.to_csv(index=False),
                file_name="funnel_transitions.csv",
            )

            st.subheader("🔎 Explore Specific Funnel Transition")
            transition_options = sankey_df.apply(
                lambda row: f"{row['From_Funnel']} → {row['To_Funnel']}", axis=1
            ).tolist()
            selected_transition = st.selectbox(
                "Select a transition", options=transition_options
            )

            if selected_transition:
                from_funnel, to_funnel = selected_transition.split(" → ")
                transition_rows = merged[
                    (merged["From_Funnel"] == from_funnel)
                    & (merged["To_Funnel"] == to_funnel)
                ]
                drill_df = transition_rows[["FromURL", "ToURL", "Anchor Text"]]
                st.dataframe(drill_df)
                st.download_button(
                    "📥 Download Transition URLs",
                    drill_df.to_csv(index=False),
                    file_name="funnel_transition_details.csv",
                )

else:
    st.info("👆 Please upload both files to begin.")
