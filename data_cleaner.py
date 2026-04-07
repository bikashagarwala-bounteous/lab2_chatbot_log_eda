"""
Loads raw chatbot_logs.csv, cleans and preprocesses it,
and saves a cleaned version for downstream use.
"""

import pandas as pd
import numpy as np
import os

RAW_PATH    = "chatbot_logs.csv"
CLEAN_PATH  = "chatbot_logs_clean.csv"


# 1. LOAD
def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[LOAD] Rows: {len(df)} | Columns: {df.shape[1]}")
    return df


# 2. INSPECT
def inspect(df: pd.DataFrame) -> None:
    print("\nSchema")
    print(df.dtypes)
    print("\nNull counts")
    print(df.isnull().sum())
    print("\nDuplicate rows")
    print(f"{df.duplicated().sum()} duplicate(s) found")
    print("\nSample")
    print(df.head(3).to_string())


# 3. CLEAN
def clean(df: pd.DataFrame) -> pd.DataFrame:

    original_len = len(df)

    # Remove exact duplicates
    df = df.drop_duplicates()
    print(f"\n[DEDUP] Removed {original_len - len(df)} duplicate row(s)")

    # Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    bad_ts = df["timestamp"].isna().sum()
    if bad_ts:
        print(f"[TIMESTAMP] Dropping {bad_ts} row(s) with unparseable timestamps")
        df = df.dropna(subset=["timestamp"])

    # Sort chronologically
    df = df.sort_values("timestamp").reset_index(drop=True)

    # Fill missing categorical columns with "unknown"
    cat_cols = ["intent", "sentiment", "channel"]
    for col in cat_cols:
        missing = df[col].isna().sum()
        if missing:
            df[col] = df[col].fillna("unknown")
            print(f"[FILL] '{col}': filled {missing} missing value(s) with 'unknown'")

    # Fill missing free-text with empty string
    text_cols = ["user_message", "bot_response"]
    for col in text_cols:
        missing = df[col].isna().sum()
        if missing:
            df[col] = df[col].fillna("")
            print(f"[FILL] '{col}': filled {missing} missing value(s) with ''")

    # Coerce boolean columns
    for col in ["resolved", "agent_handoff"]:
        df[col] = df[col].astype(str).str.strip().str.lower().map(
            {"true": True, "false": False, "1": True, "0": False}
        ).fillna(False)

    # Clamp response_time_ms (remove negative / extreme outliers)
    q_hi = df["response_time_ms"].quantile(0.99)
    outliers = (df["response_time_ms"] < 0) | (df["response_time_ms"] > q_hi * 3)
    if outliers.sum():
        df.loc[outliers, "response_time_ms"] = np.nan
        df["response_time_ms"] = df["response_time_ms"].fillna(df["response_time_ms"].median())
        print(f"[CLAMP] Fixed {outliers.sum()} outlier(s) in response_time_ms")

    # Coerce numeric columns
    for col in ["session_duration_sec", "message_count", "user_rating"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Add derived time columns
    df["date"]         = df["timestamp"].dt.date
    df["hour"]         = df["timestamp"].dt.hour
    df["day_of_week"]  = df["timestamp"].dt.day_name()
    df["week"]         = df["timestamp"].dt.isocalendar().week.astype(int)

    # Standardise string columns (strip + lower)
    str_cols = ["intent", "sentiment", "channel", "message_type"]
    for col in str_cols:
        df[col] = df[col].str.strip().str.lower()

    print(f"\n[CLEAN] Final dataset: {len(df)} rows, {df.shape[1]} columns")
    return df


# 4. SAVE
def save(df: pd.DataFrame, path: str) -> None:
    df.to_csv(path, index=False)
    print(f"\n[SAVE] Cleaned data saved → {os.path.abspath(path)}")


# MAIN
if __name__ == "__main__":
    df_raw   = load_data(RAW_PATH)
    inspect(df_raw)
    df_clean = clean(df_raw)
    save(df_clean, CLEAN_PATH)