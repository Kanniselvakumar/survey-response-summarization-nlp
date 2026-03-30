import io
import re
from typing import Any

import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from textblob import TextBlob


ASPECT_RATING_COLUMNS = [
    "Value",
    "Accessibility",
    "Service",
    "Room",
    "Cleanliness",
    "Sleep Quality",
]

ASPECT_KEYWORDS = {
    "Location": ["location", "area", "neighborhood", "near", "close", "distance", "walk"],
    "Value": ["price", "expensive", "cheap", "value", "money", "worth", "cost", "affordable"],
    "Service": ["service", "staff", "reception", "friendly", "helpful", "rude", "professional"],
    "Room": ["room", "bed", "bedroom", "comfortable", "spacious", "small", "tiny", "cozy"],
    "Cleanliness": ["clean", "dirty", "hygiene", "tidy", "spotless", "filthy", "mess"],
    "Facilities": ["pool", "gym", "breakfast", "wifi", "parking", "restaurant", "bar", "amenities"],
    "Accessibility": ["access", "wheelchair", "elevator", "lift", "stairs", "disabled"],
    "Sleep Quality": ["sleep", "bed", "noise", "quiet", "comfortable", "mattress", "pillow"],
}

REVIEW_COLUMN_CANDIDATES = [
    "review",
    "response",
    "feedback",
    "comment",
    "text",
    "message",
]

RATING_COLUMN_CANDIDATES = ["rating", "score", "stars", "overall"]
HOTEL_COLUMN_CANDIDATES = ["hotel", "property", "resort", "venue"]
LOCATION_COLUMN_CANDIDATES = ["location", "city", "region", "country", "destination"]

STOP_WORDS = ENGLISH_STOP_WORDS.union(
    {
        "did",
        "does",
        "dont",
        "didnt",
        "hotel",
        "stay",
        "stayed",
        "room",
        "rooms",
    }
)


def detect_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    normalized = {column.lower(): column for column in df.columns}

    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]

    for column in df.columns:
        lower_column = column.lower()
        if any(candidate.lower() in lower_column for candidate in candidates):
            return column

    return None


def load_csv(uploaded_bytes: bytes) -> pd.DataFrame:
    text = uploaded_bytes.decode("utf-8-sig", errors="replace")
    separators = [None, ";", ",", "\t", "|"]

    for separator in separators:
        try:
            buffer = io.StringIO(text)
            if separator is None:
                df = pd.read_csv(buffer, sep=None, engine="python")
            else:
                df = pd.read_csv(buffer, sep=separator)

            if df.shape[1] > 1 or len(df) > 0:
                return df
        except Exception:
            continue

    raise ValueError("Unable to read the uploaded file as CSV.")


def clean_text(text: Any) -> str:
    if pd.isna(text):
        return ""

    normalized = str(text)
    normalized = re.sub(r"http\S+", " ", normalized)
    normalized = re.sub(r"[^A-Za-z\s]", " ", normalized)
    normalized = normalized.lower().strip()
    words = [word for word in normalized.split() if word not in STOP_WORDS and len(word) > 2]
    return " ".join(words)


def get_sentiment(text: str) -> float:
    if not text.strip():
        return 0.0
    return float(TextBlob(text).sentiment.polarity)


def label_sentiment(score: float) -> str:
    if score > 0.1:
        return "Positive"
    if score < -0.1:
        return "Negative"
    return "Neutral"


def extract_top_keywords(texts: pd.Series, limit: int = 15) -> list[dict[str, Any]]:
    values = [text for text in texts.dropna().tolist() if str(text).strip()]
    if len(values) < 2:
        return []

    max_features = max(limit * 3, limit)
    tfidf = TfidfVectorizer(max_features=max_features, ngram_range=(1, 2))

    try:
        matrix = tfidf.fit_transform(values)
    except ValueError:
        return []

    feature_names = tfidf.get_feature_names_out()
    scores = matrix.sum(axis=0).A1
    pairs = sorted(zip(feature_names, scores), key=lambda item: item[1], reverse=True)
    return [
        {"keyword": keyword, "score": round(float(score), 3)}
        for keyword, score in pairs[:limit]
    ]


def analyze_aspect_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for aspect, keywords in ASPECT_KEYWORDS.items():
        pattern = r"\b(?:%s)\b" % "|".join(re.escape(keyword) for keyword in keywords)
        mask = df["clean_review"].str.contains(pattern, case=False, na=False, regex=True)
        aspect_reviews = df.loc[mask]

        if aspect_reviews.empty:
            continue

        mentions = int(len(aspect_reviews))
        rows.append(
            {
                "Aspect": aspect,
                "Mentions": mentions,
                "Mention %": round(mentions / len(df) * 100, 2),
                "Avg Sentiment": round(float(aspect_reviews["sentiment_score"].mean()), 3),
                "Positive %": round(
                    float((aspect_reviews["sentiment_label"] == "Positive").mean() * 100),
                    2,
                ),
                "Negative %": round(
                    float((aspect_reviews["sentiment_label"] == "Negative").mean() * 100),
                    2,
                ),
            }
        )

    if not rows:
        return pd.DataFrame()

    return pd.DataFrame(rows).sort_values("Avg Sentiment", ascending=False).reset_index(drop=True)


def analyze_topics(df: pd.DataFrame, max_topics: int = 5) -> tuple[pd.DataFrame, pd.Series | None]:
    texts = df["clean_review"].fillna("")
    non_empty = texts[texts.str.len() > 0]
    if len(non_empty) < 5:
        return pd.DataFrame(), None

    min_df = 2 if len(non_empty) >= 20 else 1

    try:
        vectorizer = CountVectorizer(
            stop_words="english",
            max_df=0.9,
            min_df=min_df,
            max_features=1000,
        )
        matrix = vectorizer.fit_transform(non_empty)
    except ValueError:
        return pd.DataFrame(), None

    feature_count = matrix.shape[1]
    if feature_count == 0:
        return pd.DataFrame(), None

    n_topics = min(max_topics, len(non_empty), feature_count)
    if n_topics <= 0:
        return pd.DataFrame(), None

    lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
    lda.fit(matrix)

    feature_names = vectorizer.get_feature_names_out()
    topic_rows: list[dict[str, Any]] = []
    topic_probabilities = lda.transform(matrix)
    dominant_topics = topic_probabilities.argmax(axis=1)

    for index, component in enumerate(lda.components_):
        top_indices = component.argsort()[-8:][::-1]
        keywords = [feature_names[position] for position in top_indices]
        share = float((dominant_topics == index).mean() * 100)
        topic_rows.append(
            {
                "Topic": f"Topic {index + 1}",
                "Keywords": ", ".join(keywords),
                "Share %": round(share, 2),
            }
        )

    assignment = pd.Series(index=non_empty.index, data=dominant_topics, dtype="int64")
    return pd.DataFrame(topic_rows), assignment


def get_representative_reviews(
    df: pd.DataFrame, original_review_column: str, sentiment: str, limit: int = 3
) -> list[dict[str, Any]]:
    subset = df.loc[df["sentiment_label"] == sentiment].copy()
    if subset.empty:
        return []

    median_score = subset["sentiment_score"].median()
    subset["distance"] = (subset["sentiment_score"] - median_score).abs()
    representative = subset.nsmallest(limit, "distance")

    results: list[dict[str, Any]] = []
    for _, row in representative.iterrows():
        item = {
            "review": str(row[original_review_column])[:350],
            "sentiment_score": round(float(row["sentiment_score"]), 3),
        }
        if "Rating" in row.index and pd.notna(row["Rating"]):
            item["rating"] = round(float(row["Rating"]), 2)
        results.append(item)

    return results


def summarize_results(
    enriched_df: pd.DataFrame,
    aspect_ratings: pd.DataFrame,
    aspect_sentiment: pd.DataFrame,
    positive_keywords: list[dict[str, Any]],
    negative_keywords: list[dict[str, Any]],
) -> str:
    total_reviews = len(enriched_df)
    positive_count = int((enriched_df["sentiment_label"] == "Positive").sum())
    negative_count = int((enriched_df["sentiment_label"] == "Negative").sum())
    neutral_count = int((enriched_df["sentiment_label"] == "Neutral").sum())

    lines = [
        "SURVEY RESPONSE EXECUTIVE SUMMARY",
        "=" * 36,
        f"Total Responses: {total_reviews:,}",
        f"Average Sentiment: {enriched_df['sentiment_score'].mean():+.3f}",
    ]

    if "Rating" in enriched_df.columns and enriched_df["Rating"].notna().any():
        lines.append(f"Average Rating: {enriched_df['Rating'].mean():.2f}")

    lines.extend(
        [
            "",
            "Sentiment Distribution",
            f"- Positive: {positive_count:,} ({positive_count / total_reviews * 100:.1f}%)",
            f"- Negative: {negative_count:,} ({negative_count / total_reviews * 100:.1f}%)",
            f"- Neutral: {neutral_count:,} ({neutral_count / total_reviews * 100:.1f}%)",
        ]
    )

    if not aspect_ratings.empty:
        lines.extend(["", "Aspect Ratings"])
        for _, row in aspect_ratings.iterrows():
            lines.append(f"- {row['Aspect']}: {row['Avg Rating']:.2f}")

    if positive_keywords:
        lines.extend(["", "Top Strengths"])
        for item in positive_keywords[:5]:
            lines.append(f"- {item['keyword'].title()}")

    if negative_keywords:
        lines.extend(["", "Top Areas For Improvement"])
        for item in negative_keywords[:5]:
            lines.append(f"- {item['keyword'].title()}")

    if not aspect_sentiment.empty:
        lines.extend(["", "Aspect Sentiment From Text"])
        for _, row in aspect_sentiment.head(5).iterrows():
            lines.append(
                f"- {row['Aspect']}: {row['Avg Sentiment']:+.3f} across {row['Mention %']:.1f}% of reviews"
            )

    return "\n".join(lines)


def analyze_reviews(
    df: pd.DataFrame,
    review_column: str,
    rating_column: str | None = None,
    hotel_column: str | None = None,
    location_column: str | None = None,
) -> dict[str, Any]:
    working_df = df.copy()
    working_df = working_df.loc[working_df[review_column].notna()].copy()
    working_df[review_column] = working_df[review_column].astype(str)
    working_df["clean_review"] = working_df[review_column].apply(clean_text)
    working_df = working_df.loc[working_df["clean_review"].str.len() > 0].reset_index(drop=True)

    if working_df.empty:
        raise ValueError("No usable text rows were found in the selected review column.")

    if rating_column:
        working_df["Rating"] = pd.to_numeric(working_df[rating_column], errors="coerce")

    working_df["sentiment_score"] = working_df["clean_review"].apply(get_sentiment)
    working_df["sentiment_label"] = working_df["sentiment_score"].apply(label_sentiment)

    sentiment_distribution = (
        working_df["sentiment_label"]
        .value_counts()
        .rename_axis("Sentiment")
        .reset_index(name="Count")
    )
    sentiment_distribution["Share %"] = (
        sentiment_distribution["Count"] / len(working_df) * 100
    ).round(2)

    available_aspects = [column for column in ASPECT_RATING_COLUMNS if column in working_df.columns]
    aspect_ratings = pd.DataFrame()
    if available_aspects:
        numeric_aspects = working_df[available_aspects].apply(pd.to_numeric, errors="coerce")
        aspect_ratings = (
            numeric_aspects.mean()
            .sort_values(ascending=False)
            .rename_axis("Aspect")
            .reset_index(name="Avg Rating")
        )
        aspect_ratings["Avg Rating"] = aspect_ratings["Avg Rating"].round(2)

    aspect_sentiment = analyze_aspect_sentiment(working_df)
    positive_keywords = extract_top_keywords(
        working_df.loc[working_df["sentiment_label"] == "Positive", "clean_review"]
    )
    negative_keywords = extract_top_keywords(
        working_df.loc[working_df["sentiment_label"] == "Negative", "clean_review"]
    )

    topics_df, topic_assignment = analyze_topics(working_df)
    if topic_assignment is not None:
        working_df["dominant_topic"] = pd.NA
        working_df.loc[topic_assignment.index, "dominant_topic"] = topic_assignment + 1

    hotel_stats = pd.DataFrame()
    if hotel_column and "Rating" in working_df.columns:
        hotel_stats = (
            working_df.groupby(hotel_column)
            .agg(
                Avg_Rating=("Rating", "mean"),
                Avg_Sentiment=("sentiment_score", "mean"),
                Review_Count=(review_column, "count"),
            )
            .sort_values(["Avg_Rating", "Review_Count"], ascending=[False, False])
            .head(10)
            .reset_index()
        )
        hotel_stats["Avg_Rating"] = hotel_stats["Avg_Rating"].round(2)
        hotel_stats["Avg_Sentiment"] = hotel_stats["Avg_Sentiment"].round(3)

    location_stats = pd.DataFrame()
    if location_column and "Rating" in working_df.columns:
        location_stats = (
            working_df.groupby(location_column)
            .agg(
                Avg_Rating=("Rating", "mean"),
                Avg_Sentiment=("sentiment_score", "mean"),
                Review_Count=(review_column, "count"),
            )
            .sort_values(["Avg_Rating", "Review_Count"], ascending=[False, False])
            .head(10)
            .reset_index()
        )
        location_stats["Avg_Rating"] = location_stats["Avg_Rating"].round(2)
        location_stats["Avg_Sentiment"] = location_stats["Avg_Sentiment"].round(3)

    positive_examples = get_representative_reviews(working_df, review_column, "Positive")
    negative_examples = get_representative_reviews(working_df, review_column, "Negative")

    summary_text = summarize_results(
        working_df,
        aspect_ratings,
        aspect_sentiment,
        positive_keywords,
        negative_keywords,
    )

    metrics = {
        "total_reviews": int(len(working_df)),
        "average_sentiment": round(float(working_df["sentiment_score"].mean()), 3),
        "positive_reviews": int((working_df["sentiment_label"] == "Positive").sum()),
        "negative_reviews": int((working_df["sentiment_label"] == "Negative").sum()),
        "neutral_reviews": int((working_df["sentiment_label"] == "Neutral").sum()),
    }

    if "Rating" in working_df.columns and working_df["Rating"].notna().any():
        metrics["average_rating"] = round(float(working_df["Rating"].mean()), 2)

    return {
        "data": working_df,
        "metrics": metrics,
        "sentiment_distribution": sentiment_distribution,
        "aspect_ratings": aspect_ratings,
        "aspect_sentiment": aspect_sentiment,
        "positive_keywords": positive_keywords,
        "negative_keywords": negative_keywords,
        "topics": topics_df,
        "hotel_stats": hotel_stats,
        "location_stats": location_stats,
        "positive_examples": positive_examples,
        "negative_examples": negative_examples,
        "summary_text": summary_text,
    }
