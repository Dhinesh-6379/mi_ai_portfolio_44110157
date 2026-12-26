"""Job Posting Skill Extractor - Streamlit + Groq + Pandas (T.I.M.E. AI-11)."""
import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

import skill_core as core

load_dotenv()
REQUIRED = ["job_id", "company", "role", "location", "experience", "description"]

st.set_page_config(page_title="Job Posting Skill Extractor", page_icon="🧭", layout="wide")


def get_api_key():
    """Read the Groq key from Streamlit Secrets or a local .env file."""
    try:
        key = st.secrets.get("GROQ_API_KEY")
    except Exception:
        key = None
    return key or os.getenv("GROQ_API_KEY")


@st.cache_resource
def get_client(key):
    from groq import Groq
    return Groq(api_key=key)


def load_csv(file):
    """Read and validate the uploaded job-postings CSV."""
    try:
        df = pd.read_csv(file)
    except pd.errors.EmptyDataError:
        return None, "The file is empty. Please upload a CSV with job postings."
    except Exception as e:
        return None, f"Could not read this file as CSV: {e}"

    if df.empty:
        return None, "The CSV has headers but no rows."

    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        return None, (
            f"Wrong file: missing required column(s): {', '.join(missing)}. "
            f"Expected: {', '.join(REQUIRED)}."
        )

    df = df.dropna(subset=["description"]).copy()
    df["description"] = df["description"].astype(str)
    df = df[df["description"].str.strip() != ""]

    if df.empty:
        return None, "All descriptions are empty."

    return df.reset_index(drop=True), None


st.title("🧭 Job Posting Skill Extractor")
st.caption(
    "Upload job postings, extract the skills they ask for, "
    "and see which skills are most in demand per role."
)

with st.sidebar:
    st.header("Settings")
    model = st.text_input("Groq model", core.DEFAULT_MODEL)
    prompt_name = st.selectbox(
        "Extraction prompt",
        ["extract_skills_v1", "extract_skills_v2"],
        index=0,
        help="v2 adds 'only explicit skills' rules.",
    )
    hide_company = st.checkbox(
        "Hide company names",
        value=True,
        help="Recommended when the data is real.",
    )
    st.markdown("---")
    st.caption(
        "All counts are computed with pandas. "
        "The LLM only extracts skills and writes the summary."
    )

file = st.file_uploader("Upload job_postings.csv", type=["csv"])
if file is None:
    st.info(
        "Upload a CSV with columns: "
        + ", ".join(REQUIRED)
        + ". A sample is in `data/job_postings.csv`."
    )
    st.stop()

df, err = load_csv(file)
if err:
    st.error(err)
    st.stop()

shown = df.drop(columns=["company"]) if hide_company else df
st.subheader(f"Preview ({len(df)} postings)")
st.dataframe(shown, width="stretch", height=250)

# ---------------- Extraction ----------------
st.subheader("1. Extract skills")
n_rows = st.slider("Postings to process", 1, len(df), len(df))
key = get_api_key()

if not key:
    st.warning(
        "GROQ_API_KEY not found. Add it to Streamlit secrets "
        "or a local .env file."
    )

if st.button("Extract skills", type="primary", disabled=not key):
    client = get_client(key)
    rows, errors = [], []
    bar = st.progress(0.0, text="Extracting...")

    for i, (_, r) in enumerate(df.head(n_rows).iterrows(), start=1):
        try:
            kept, dropped, n_raw = core.extract_skills(
                client, r["description"], model, prompt_name
            )
        except core.ExtractionError as e:
            errors.append(
                {
                    "job_id": str(r["job_id"]),
                    "role": str(r["role"]),
                    "error": str(e),
                }
            )
            kept, dropped, n_raw = [], [], 0
        except Exception as e:
            # Keep unexpected errors visible rather than hiding their cause.
            errors.append(
                {
                    "job_id": str(r["job_id"]),
                    "role": str(r["role"]),
                    "error": f"Unexpected {type(e).__name__}: {e}",
                }
            )
            kept, dropped, n_raw = [], [], 0

        rows.append(
            {
                "job_id": r["job_id"],
                "company": r["company"],
                "role": r["role"],
                "location": r["location"],
                "experience": r["experience"],
                "skills": kept,
                "dropped": dropped,
                "raw_count": n_raw,
            }
        )
        bar.progress(i / n_rows, text=f"Processed {i}/{n_rows}")

    bar.empty()
    st.session_state["results"] = pd.DataFrame(rows)
    st.session_state["errors"] = errors
    st.session_state["summaries"] = {}

res = st.session_state.get("results")
if res is None:
    st.stop()

errors = st.session_state.get("errors", [])

# Show the actual error text directly on the page.
if errors:
    st.error(
        f"{len(errors)} posting(s) failed. The detailed errors are shown below."
    )
    st.subheader("Failure details")
    error_df = pd.DataFrame(errors, columns=["job_id", "role", "error"])
    st.dataframe(error_df, width="stretch", hide_index=True)
    st.download_button(
        "Download failure details (CSV)",
        error_df.to_csv(index=False).encode("utf-8"),
        "skill_extraction_failures.csv",
        "text/csv",
    )
else:
    st.success("All selected postings were processed without API errors.")

# ---------------- Verification report (Responsible AI) ----------------
raw_total = int(res["raw_count"].sum())
dropped_total = int(res["dropped"].map(len).sum())
kept_total = int(res["skills"].map(len).sum())

c1, c2, c3 = st.columns(3)
c1.metric("Skills returned by LLM", raw_total)
c2.metric("Dropped by verification check", dropped_total)
c3.metric("Verified skills kept", kept_total)

if raw_total:
    st.caption(
        f"Extraction precision after check: "
        f"{100 * (raw_total - dropped_total) / raw_total:.1f}% "
        "were present (or had a listed synonym) in the description."
    )

if kept_total == 0:
    st.warning(
        "No verified skills were found. Check the failure details above. "
        "If there are no API errors, try another prompt/model or inspect "
        "the job descriptions."
    )
    st.stop()

with st.expander("Dropped skills (failed the substring/synonym check)"):
    dr = res[res["dropped"].map(len) > 0][
        ["job_id", "role", "dropped"]
    ].copy()
    dr["dropped"] = dr["dropped"].map(", ".join)
    st.dataframe(dr, width="stretch", hide_index=True)

# ---------------- Frequency (pandas) ----------------
long = (
    res[["job_id", "role", "skills"]]
    .explode("skills")
    .dropna(subset=["skills"])
)
long = long.drop_duplicates(["job_id", "skills"]).rename(
    columns={"skills": "skill"}
)
freq = long.groupby(["role", "skill"]).size().reset_index(name="postings")
postings_per_role = res.groupby("role").size()
freq["pct_of_postings"] = (
    100 * freq["postings"] / freq["role"].map(postings_per_role)
).round(1)
freq = freq.sort_values(
    ["role", "postings", "skill"],
    ascending=[True, False, True],
)

st.subheader("2. Skill demand by role")
role = st.selectbox("Role", sorted(res["role"].unique()))
top = freq[freq["role"] == role].head(10)
n_role = int(postings_per_role[role])

st.markdown(f"**Top 10 skills for {role}** ({n_role} postings)")
st.bar_chart(top.set_index("skill")["postings"], horizontal=True)
st.dataframe(
    top[["skill", "postings", "pct_of_postings"]],
    width="stretch",
    hide_index=True,
)

if st.button("Write skill-demand summary"):
    table_text = "\n".join(
        f"{s}: {n}" for s, n in zip(top["skill"], top["postings"])
    )
    try:
        st.session_state.setdefault("summaries", {})[role] = (
            core.write_summary(get_client(key), role, table_text, n_role, model)
        )
    except core.ExtractionError as e:
        st.error(f"Could not write the summary: {e}")

summary = st.session_state.get("summaries", {}).get(role)
if summary:
    st.info(summary)

# ---------------- Table + downloads ----------------
st.subheader("3. Extracted skills table")
table = res.copy()
table["skills"] = table["skills"].map(", ".join)
table = table.drop(columns=["dropped", "raw_count"])

if hide_company:
    table = table.drop(columns=["company"])

st.dataframe(table, width="stretch")

d1, d2 = st.columns(2)
d1.download_button(
    "⬇ Extracted skills per posting (CSV)",
    table.to_csv(index=False).encode("utf-8"),
    "extracted_skills.csv",
    "text/csv",
)
d2.download_button(
    "⬇ Skill frequency per role (CSV)",
    freq.to_csv(index=False).encode("utf-8"),
    "skill_frequency_by_role.csv",
    "text/csv",
)
