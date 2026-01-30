import streamlit as st
import pandas as pd
import duckdb
import io
import plotly.graph_objects as go
import re
from urllib.parse import urlparse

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
}

TOKEN_STOPWORDS = {
    "the",
    "and",
    "for",
    "with",
    "this",
    "that",
    "from",
    "your",
    "our",
    "home",
    "index",
    "page",
    "blog",
}

INBOUND_RANGE_ORDER = ["0", "1-5", "6-10", "11-20", "21-40", "41+"]
INBOUND_RANGE_COLORS = {
    "1-5": "#fbeee6",
    "6-10": "#fcf3cf",
    "11-20": "#e8f8f5",
    "21-40": "#eaf2f8",
}


def inbound_range_label(count):
    if 1 <= count <= 5:
        return "1-5"
    if 6 <= count <= 10:
        return "6-10"
    if 11 <= count <= 20:
        return "11-20"
    if 21 <= count <= 40:
        return "21-40"
    if count == 0:
        return "0"
    return "41+"


def highlight_inbound_range(row):
    color = INBOUND_RANGE_COLORS.get(row.get("InboundRange"))
    if not color:
        return [""] * len(row)
    return [f"background-color: {color}"] * len(row)


def normalize_anchor_text(value):
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip().lower()
    return re.sub(r"\s+", " ", text)


def extract_tokens(text, min_len=3):
    if text is None or pd.isna(text):
        return []
    tokens = re.split(r"[^a-z0-9]+", str(text).lower())
    cleaned = []
    for token in tokens:
        if len(token) < min_len:
            continue
        if token.isdigit():
            continue
        if token in TOKEN_STOPWORDS:
            continue
        cleaned.append(token)
    return cleaned


def extract_url_tokens(url, min_len=3):
    if url is None or pd.isna(url):
        return []
    parsed = urlparse(str(url))
    path = parsed.path or ""
    return extract_tokens(path, min_len=min_len)


def build_page_terms(pages_df, min_len=3):
    terms = {}
    if "URL" not in pages_df.columns:
        return terms
    if "Topic" in pages_df.columns:
        topics = pages_df["Topic"]
    else:
        topics = pd.Series([""] * len(pages_df))
    for url, topic in zip(pages_df["URL"], topics):
        token_set = set(extract_tokens(topic, min_len=min_len))
        token_set.update(extract_url_tokens(url, min_len=min_len))
        terms[url] = token_set
    return terms


def flag_anchor_issues(anchors_df, pages_df, min_len=3):
    if anchors_df.empty or pages_df.empty:
        return pd.DataFrame(columns=list(anchors_df.columns) + ["AnchorIssue"])

    page_terms = build_page_terms(pages_df, min_len=min_len)
    if not page_terms:
        return pd.DataFrame(columns=list(anchors_df.columns) + ["AnchorIssue"])

    subset = anchors_df[anchors_df["ToURL"].isin(page_terms.keys())].copy()
    if subset.empty:
        return pd.DataFrame(columns=list(anchors_df.columns) + ["AnchorIssue"])

    def classify(row):
        anchor_norm = normalize_anchor_text(row.get("Anchor Text"))
        reasons = []
        if not anchor_norm:
            reasons.append("Empty anchor")
        elif anchor_norm in GENERIC_ANCHORS:
            reasons.append("Generic anchor")
        terms = page_terms.get(row.get("ToURL"), set())
        if terms and not any(term in anchor_norm for term in terms):
            reasons.append("No topic/slug match")
        return ", ".join(reasons)

    subset["AnchorIssue"] = subset.apply(classify, axis=1)
    return subset[subset["AnchorIssue"] != ""]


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
            gap_df["InboundRange"] = gap_df["InboundLinks"].apply(inbound_range_label)

            max_links = int(gap_df["InboundLinks"].max()) if not gap_df.empty else 0
            threshold = st.slider("Maximum Inbound Links", 0, max_links, max_links)

            filtered = gap_df[
                gap_df["InboundLinks"] <= threshold
            ][["URL", "Funnel", "Topic", "Geo", "InboundLinks", "InboundRange"]]

            st.caption(
                "Inbound ranges highlighted: 1-5, 6-10, 11-20, 21-40."
            )
            st.dataframe(
                filtered.style.apply(highlight_inbound_range, axis=1),
                use_container_width=True,
            )
            st.download_button(
                "📥 Download Gap Results",
                filtered.to_csv(index=False),
                file_name="gap_analysis.csv",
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
                    ][["FromURL", "Anchor Text", "Link Position"]].copy()
                    st.write(f"Inbound links pointing to `{selected_url}`:")
                    st.dataframe(link_details, use_container_width=True)

                    if link_details.empty:
                        st.info("No inbound anchors for this page.")
                    else:
                        st.subheader("Anchor Text Density")
                        total_links = len(link_details)
                        anchor_density = (
                            link_details["Anchor Text"]
                            .fillna("(empty)")
                            .value_counts()
                            .reset_index()
                            .rename(columns={"index": "Anchor Text", "Anchor Text": "Count"})
                        )
                        anchor_density["Density"] = anchor_density["Count"] / total_links
                        anchor_density["DensityPct"] = anchor_density["Density"].map(
                            lambda x: f"{x:.1%}"
                        )
                        anchor_density = anchor_density.sort_values(
                            "Density", ascending=False
                        )
                        st.dataframe(
                            anchor_density[["Anchor Text", "Count", "DensityPct"]],
                            use_container_width=True,
                        )
                        st.download_button(
                            "📥 Download Anchor Density",
                            anchor_density[["Anchor Text", "Count", "DensityPct"]].to_csv(
                                index=False
                            ),
                            file_name="anchor_density.csv",
                        )

                        st.subheader("Possible Anchor Mismatches (Heuristic)")
                        st.caption(
                            "Flags generic anchors or anchors that do not include target "
                            "page topic or URL keywords."
                        )
                        show_flagged = st.checkbox(
                            "Show possible mismatched anchors",
                            value=False,
                            key="show_flagged_anchors",
                        )
                        if show_flagged:
                            flagged_df = flag_anchor_issues(anchors_df, pages_df)
                            if flagged_df.empty:
                                st.write("No anchors flagged by this heuristic.")
                            else:
                                summary = (
                                    flagged_df.groupby("ToURL")
                                    .size()
                                    .reset_index(name="FlaggedAnchors")
                                    .sort_values("FlaggedAnchors", ascending=False)
                                )
                                st.dataframe(summary, use_container_width=True)

                                options = summary["ToURL"].tolist()
                                if selected_url in options:
                                    default_index = options.index(selected_url)
                                else:
                                    default_index = 0
                                inspect_url = st.selectbox(
                                    "Inspect flagged anchors for page",
                                    options=options,
                                    index=default_index,
                                    key="flagged_anchor_url",
                                )
                                flagged_details = flagged_df[
                                    flagged_df["ToURL"] == inspect_url
                                ][
                                    ["FromURL", "ToURL", "Anchor Text", "Link Position", "AnchorIssue"]
                                ]
                                st.dataframe(flagged_details, use_container_width=True)
                                st.download_button(
                                    "📥 Download Flagged Anchors",
                                    flagged_details.to_csv(index=False),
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
