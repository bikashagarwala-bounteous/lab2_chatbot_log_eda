"""
Loads the cleaned chatbot log CSV and computes all KPIs
used by the Streamlit dashboard. Also prints a summary report.
"""

import pandas as pd
import numpy as np


CLEAN_PATH = "chatbot_logs_clean.csv"

# LOAD
def load_clean(path: str = CLEAN_PATH) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["timestamp"])
    df["date"] = pd.to_datetime(df["date"])
    return df


# KPI COMPUTATION
def compute_kpis(df: pd.DataFrame) -> dict:
    kpis = {}

    # Conversation volume
    kpis["total_conversations"]     = len(df)
    kpis["total_sessions"]          = df["session_id"].nunique()
    kpis["unique_users"]            = df["user_id"].nunique()

    # Resolution
    kpis["resolution_rate"]         = round(df["resolved"].mean() * 100, 2)         # %
    kpis["agent_handoff_rate"]      = round(df["agent_handoff"].mean() * 100, 2)    # %
    kpis["resolved_without_agent"]  = round(
        df[df["agent_handoff"] == False]["resolved"].mean() * 100, 2
    )

    # Response time
    kpis["avg_response_time_ms"]    = round(df["response_time_ms"].mean(), 1)
    kpis["median_response_time_ms"] = round(df["response_time_ms"].median(), 1)
    kpis["p95_response_time_ms"]    = round(df["response_time_ms"].quantile(0.95), 1)

    # Session / engagement
    kpis["avg_session_duration_sec"] = round(df["session_duration_sec"].mean(), 1)
    kpis["avg_messages_per_conv"]    = round(df["message_count"].mean(), 2)
    kpis["avg_user_rating"]          = round(df["user_rating"].mean(), 2)

    # Sentiment split
    sent = df["sentiment"].value_counts(normalize=True) * 100
    kpis["pct_positive"]  = round(sent.get("positive", 0), 2)
    kpis["pct_neutral"]   = round(sent.get("neutral", 0), 2)
    kpis["pct_negative"]  = round(sent.get("negative", 0), 2)

    # Channel split
    kpis["channel_counts"] = df["channel"].value_counts().to_dict()

    return kpis


# AGGREGATIONS (used as chart data)
def daily_volume(df: pd.DataFrame) -> pd.DataFrame:
    """Conversations per day."""
    return (
        df.groupby("date")
        .size()
        .reset_index(name="conversations")
        .sort_values("date")
    )


def hourly_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Conversations by hour of day."""
    return (
        df.groupby("hour")
        .size()
        .reset_index(name="conversations")
        .sort_values("hour")
    )


def resolution_by_intent(df: pd.DataFrame) -> pd.DataFrame:
    """Resolution rate per intent category."""
    return (
        df.groupby("intent")
        .agg(
            total=("resolved", "count"),
            resolved=("resolved", "sum"),
        )
        .assign(resolution_rate=lambda x: round(x["resolved"] / x["total"] * 100, 1))
        .reset_index()
        .sort_values("resolution_rate", ascending=False)
    )


def avg_response_time_by_intent(df: pd.DataFrame) -> pd.DataFrame:
    """Average response time (ms) per intent."""
    return (
        df.groupby("intent")["response_time_ms"]
        .mean()
        .round(1)
        .reset_index(name="avg_response_time_ms")
        .sort_values("avg_response_time_ms", ascending=False)
    )


def sentiment_trend(df: pd.DataFrame) -> pd.DataFrame:
    """Daily sentiment count (positive / neutral / negative)."""
    return (
        df.groupby(["date", "sentiment"])
        .size()
        .reset_index(name="count")
        .pivot(index="date", columns="sentiment", values="count")
        .fillna(0)
        .reset_index()
    )


def channel_performance(df: pd.DataFrame) -> pd.DataFrame:
    """KPIs broken down by channel."""
    return (
        df.groupby("channel")
        .agg(
            conversations=("conversation_id", "count"),
            resolution_rate=("resolved", lambda x: round(x.mean() * 100, 1)),
            avg_response_time_ms=("response_time_ms", lambda x: round(x.mean(), 1)),
            avg_rating=("user_rating", lambda x: round(x.mean(), 2)),
        )
        .reset_index()
    )


def handoff_by_intent(df: pd.DataFrame) -> pd.DataFrame:
    """Agent handoff rate per intent."""
    return (
        df.groupby("intent")
        .agg(
            total=("agent_handoff", "count"),
            handoffs=("agent_handoff", "sum"),
        )
        .assign(handoff_rate=lambda x: round(x["handoffs"] / x["total"] * 100, 1))
        .reset_index()
        .sort_values("handoff_rate", ascending=False)
    )


def rating_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Distribution of user ratings."""
    return (
        df["user_rating"]
        .dropna()
        .astype(int)
        .value_counts()
        .sort_index()
        .rename_axis("user_rating")
        .reset_index(name="count")
    )


# PRINT SUMMARY REPORT
def print_report(kpis: dict, df: pd.DataFrame) -> None:
    print("=" * 56)
    print("CHATBOT LOG — EDA SUMMARY REPORT")
    print("=" * 56)

    print("\nVolume")
    print(f"Total Conversations  : {kpis['total_conversations']}")
    print(f"Unique Sessions      : {kpis['total_sessions']}")
    print(f"Unique Users         : {kpis['unique_users']}")

    print("\nResolution")
    print(f"Resolution Rate      : {kpis['resolution_rate']}%")
    print(f"Agent Handoff Rate   : {kpis['agent_handoff_rate']}%")
    print(f"Resolved w/o Agent   : {kpis['resolved_without_agent']}%")

    print("\nResponse Time")
    print(f"Average              : {kpis['avg_response_time_ms']} ms")
    print(f"Median               : {kpis['median_response_time_ms']} ms")
    print(f"95th Percentile      : {kpis['p95_response_time_ms']} ms")

    print("\nEngagement")
    print(f"Avg Session Duration : {kpis['avg_session_duration_sec']} sec")
    print(f"Avg Messages / Conv  : {kpis['avg_messages_per_conv']}")
    print(f"Avg User Rating      : {kpis['avg_user_rating']} / 5")

    print("\nSentiment")
    print(f"Positive  : {kpis['pct_positive']}%")
    print(f"Neutral   : {kpis['pct_neutral']}%")
    print(f"Negative  : {kpis['pct_negative']}%")

    print("\nTop 5 Intents by Volume")
    top_intents = df["intent"].value_counts().head(5)
    for intent, cnt in top_intents.items():
        print(f"{intent:<30} {cnt}")

    print("\nResolution by Intent (top 5 worst)")
    rint = resolution_by_intent(df).sort_values("resolution_rate").head(5)
    for _, row in rint.iterrows():
        print(f"{row['intent']:<30} {row['resolution_rate']}%")

    print("=" * 56)


# MAIN
if __name__ == "__main__":
    df   = load_clean()
    kpis = compute_kpis(df)
    print_report(kpis, df)