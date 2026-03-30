import pandas as pd
import streamlit as st
from wordcloud import WordCloud

from analysis_engine import (
    HOTEL_COLUMN_CANDIDATES,
    LOCATION_COLUMN_CANDIDATES,
    RATING_COLUMN_CANDIDATES,
    REVIEW_COLUMN_CANDIDATES,
    analyze_reviews,
    detect_column,
    load_csv,
)


st.set_page_config(
    page_title="Survey Response Summarizer",
    page_icon=":bar_chart:",
    layout="wide",
)


@st.cache_data(show_spinner=False)
def load_dataset(uploaded_bytes: bytes) -> pd.DataFrame:
    return load_csv(uploaded_bytes)


@st.cache_data(show_spinner=False)
def run_analysis(
    uploaded_bytes: bytes,
    review_column: str,
    rating_column: str | None,
    hotel_column: str | None,
    location_column: str | None,
) -> dict:
    dataframe = load_csv(uploaded_bytes)
    return analyze_reviews(
        dataframe,
        review_column=review_column,
        rating_column=rating_column,
        hotel_column=hotel_column,
        location_column=location_column,
    )


def optional_column(label: str, columns: list[str], default_value: str | None) -> str | None:
    options = ["None"] + columns
    default_index = options.index(default_value) if default_value in options else 0
    selected = st.selectbox(label, options, index=default_index)
    return None if selected == "None" else selected


def df_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def render_keyword_table(title: str, items: list[dict]) -> None:
    st.subheader(title)
    if not items:
        st.info("Not enough matching responses to extract keywords yet.")
        return

    st.dataframe(pd.DataFrame(items), use_container_width=True, hide_index=True)


def render_examples(title: str, items: list[dict]) -> None:
    st.subheader(title)
    if not items:
        st.info("No representative responses found for this sentiment.")
        return

    for index, item in enumerate(items, start=1):
        rating_text = f" | Rating: {item['rating']}" if "rating" in item else ""
        st.markdown(
            f"**{index}. Sentiment: {item['sentiment_score']:+.3f}{rating_text}**\n\n{item['review']}"
        )


def render_wordcloud(label: str, text: str, background_color: str, colormap: str) -> None:
    st.subheader(label)
    if not text.strip():
        st.info("Not enough text is available to render a word cloud.")
        return

    try:
        image = WordCloud(
            width=1200,
            height=600,
            background_color=background_color,
            colormap=colormap,
            max_words=100,
        ).generate(text)
    except ValueError:
        st.info("Not enough meaningful words were available for a word cloud.")
        return

    st.image(image.to_array(), use_container_width=True)


st.title("Survey Response Summarization")
st.caption("Upload a CSV file to generate sentiment insights, aspect analysis, topics, and an executive summary.")

with st.sidebar:
    st.header("Deployable App")
    st.write(
        "This interface replaces the Colab upload flow from the notebook so the project can run as a Render web service."
    )
    st.write("Expected inputs: one review text column and optional rating, hotel, or location columns.")

uploaded_file = st.file_uploader("Upload survey or review CSV", type=["csv"])

if not uploaded_file:
    st.info("Upload a CSV file to start the analysis.")
    st.stop()

file_bytes = uploaded_file.getvalue()

try:
    source_df = load_dataset(file_bytes)
except Exception as exc:
    st.error(f"Could not read the uploaded file: {exc}")
    st.stop()

st.success(f"Loaded {len(source_df):,} rows and {len(source_df.columns):,} columns from `{uploaded_file.name}`.")
st.dataframe(source_df.head(10), use_container_width=True)

columns = source_df.columns.tolist()
default_review = detect_column(source_df, REVIEW_COLUMN_CANDIDATES)
default_rating = detect_column(source_df, RATING_COLUMN_CANDIDATES)
default_hotel = detect_column(source_df, HOTEL_COLUMN_CANDIDATES)
default_location = detect_column(source_df, LOCATION_COLUMN_CANDIDATES)

st.markdown("### Column Mapping")
selected_review = st.selectbox(
    "Review text column",
    columns,
    index=columns.index(default_review) if default_review in columns else 0,
)

col1, col2, col3 = st.columns(3)
with col1:
    selected_rating = optional_column("Rating column", columns, default_rating)
with col2:
    selected_hotel = optional_column("Hotel column", columns, default_hotel)
with col3:
    selected_location = optional_column("Location column", columns, default_location)

with st.spinner("Analyzing survey responses..."):
    try:
        results = run_analysis(
            file_bytes,
            review_column=selected_review,
            rating_column=selected_rating,
            hotel_column=selected_hotel,
            location_column=selected_location,
        )
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()

metrics = results["metrics"]
metric_columns = st.columns(6 if "average_rating" in metrics else 5)
metric_columns[0].metric("Responses", f"{metrics['total_reviews']:,}")
metric_columns[1].metric("Avg Sentiment", f"{metrics['average_sentiment']:+.3f}")
metric_columns[2].metric("Positive", f"{metrics['positive_reviews']:,}")
metric_columns[3].metric("Negative", f"{metrics['negative_reviews']:,}")
metric_columns[4].metric("Neutral", f"{metrics['neutral_reviews']:,}")
if "average_rating" in metrics:
    metric_columns[5].metric("Avg Rating", f"{metrics['average_rating']:.2f}")

st.markdown("### Sentiment Distribution")
st.dataframe(results["sentiment_distribution"], use_container_width=True, hide_index=True)
st.bar_chart(results["sentiment_distribution"].set_index("Sentiment")["Count"])

if not results["aspect_ratings"].empty:
    st.markdown("### Aspect Ratings")
    st.dataframe(results["aspect_ratings"], use_container_width=True, hide_index=True)
    st.bar_chart(results["aspect_ratings"].set_index("Aspect")["Avg Rating"])

if not results["aspect_sentiment"].empty:
    st.markdown("### Aspect Sentiment From Text")
    st.dataframe(results["aspect_sentiment"], use_container_width=True, hide_index=True)
    st.bar_chart(results["aspect_sentiment"].set_index("Aspect")["Avg Sentiment"])

keyword_col1, keyword_col2 = st.columns(2)
with keyword_col1:
    render_keyword_table("Positive Keywords", results["positive_keywords"])
with keyword_col2:
    render_keyword_table("Negative Keywords", results["negative_keywords"])

wordcloud_col1, wordcloud_col2 = st.columns(2)
with wordcloud_col1:
    positive_text = " ".join(
        results["data"].loc[results["data"]["sentiment_label"] == "Positive", "clean_review"]
    )
    render_wordcloud("Positive Word Cloud", positive_text, "white", "Greens")
with wordcloud_col2:
    negative_text = " ".join(
        results["data"].loc[results["data"]["sentiment_label"] == "Negative", "clean_review"]
    )
    render_wordcloud("Negative Word Cloud", negative_text, "black", "Reds")

if not results["topics"].empty:
    st.markdown("### Topic Modeling")
    st.dataframe(results["topics"], use_container_width=True, hide_index=True)

if not results["hotel_stats"].empty:
    st.markdown("### Top Hotels")
    st.dataframe(results["hotel_stats"], use_container_width=True, hide_index=True)

if not results["location_stats"].empty:
    st.markdown("### Top Locations")
    st.dataframe(results["location_stats"], use_container_width=True, hide_index=True)

sample_col1, sample_col2 = st.columns(2)
with sample_col1:
    render_examples("Representative Positive Responses", results["positive_examples"])
with sample_col2:
    render_examples("Representative Negative Responses", results["negative_examples"])

st.markdown("### Executive Summary")
st.code(results["summary_text"], language="text")

download_col1, download_col2, download_col3 = st.columns(3)
with download_col1:
    st.download_button(
        "Download Enriched CSV",
        data=df_to_csv_bytes(results["data"]),
        file_name="survey_analysis.csv",
        mime="text/csv",
    )
with download_col2:
    st.download_button(
        "Download Summary",
        data=results["summary_text"].encode("utf-8"),
        file_name="executive_summary.txt",
        mime="text/plain",
    )
with download_col3:
    st.download_button(
        "Download Topics CSV",
        data=df_to_csv_bytes(results["topics"]) if not results["topics"].empty else b"",
        file_name="topics.csv",
        mime="text/csv",
        disabled=results["topics"].empty,
    )
