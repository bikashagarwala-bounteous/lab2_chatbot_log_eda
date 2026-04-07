"""
Streamlit dashboard for Chatbot Log EDA.
Run with:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_cleaner import load_data, clean
from eda import (
    compute_kpis,
    daily_volume,
    hourly_distribution,
    resolution_by_intent,
    avg_response_time_by_intent,
    sentiment_trend,
    channel_performance,
    handoff_by_intent,
    rating_distribution,
)

# CONFIG
st.set_page_config(
    page_title="Chatbot Analytics Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Colour palette
BRAND   = "#6C63FF"
SUCCESS = "#22C55E"
WARNING = "#F59E0B"
DANGER  = "#EF4444"
NEUTRAL = "#64748B"
BG_CARD = "#1E293B"

# Global Plotly theme
PLOT_THEME = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#CBD5E1", family="Inter, sans-serif"),
    margin=dict(l=16, r=16, t=40, b=16),
)

# LOAD & CACHE DATA
@st.cache_data
def get_data(path: str = "chatbot_logs.csv") -> pd.DataFrame:
    raw = load_data(path)
    return clean(raw)


@st.cache_data
def get_kpis(df: pd.DataFrame) -> dict:
    return compute_kpis(df)


# SIDEBAR — FILTERS
def sidebar_filters(df: pd.DataFrame):
    st.sidebar.image(
        "https://img.icons8.com/fluency/96/chatbot.png", width=64
    )
    st.sidebar.title("🤖 Chatbot Analytics")
    st.sidebar.markdown("---")

    # Date range
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()
    start, end = st.sidebar.date_input(
        "📅 Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    # Channel
    channels = ["All"] + sorted(df["channel"].unique().tolist())
    channel  = st.sidebar.selectbox("📡 Channel", channels)

    # Intent
    intents = ["All"] + sorted(df["intent"].unique().tolist())
    intent  = st.sidebar.selectbox("🎯 Intent", intents)

    # Sentiment
    sentiments = ["All"] + sorted(df["sentiment"].unique().tolist())
    sentiment  = st.sidebar.selectbox("💬 Sentiment", sentiments)

    st.sidebar.markdown("---")
    st.sidebar.caption("Data: chatbot_logs.csv")

    return start, end, channel, intent, sentiment


def apply_filters(df, start, end, channel, intent, sentiment):
    mask = (df["timestamp"].dt.date >= start) & (df["timestamp"].dt.date <= end)
    if channel  != "All": mask &= df["channel"]   == channel
    if intent   != "All": mask &= df["intent"]    == intent
    if sentiment!= "All": mask &= df["sentiment"] == sentiment
    return df[mask].copy()


# HELPERS
def hex_to_rgba(hex_color, alpha=0.15):
    hex_color = hex_color.lstrip("#")
    r, g, b = int(hex_color[0:2], 16), int(hex_color[2:4], 16), int(hex_color[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"

def kpi_card(label: str, value, delta: str = "", color: str = BRAND):
    """Render a styled KPI metric."""
    st.metric(label=label, value=value, delta=delta if delta else None)


def section(title: str):
    st.markdown(f"### {title}")
    st.markdown('<hr style="border:1px solid #334155;margin:4px 0 16px"/>', unsafe_allow_html=True)


# CHART BUILDERS
def chart_daily_volume(df):
    data = daily_volume(df)
    fig = px.area(
        data, x="date", y="conversations",
        title="Daily Conversation Volume",
        color_discrete_sequence=[BRAND],
    )
    fig.update_traces(fill="tozeroy", line_width=2)
    fig.update_layout(**PLOT_THEME)
    return fig


def chart_hourly(df):
    data = hourly_distribution(df)
    fig = px.bar(
        data, x="hour", y="conversations",
        title="Conversations by Hour of Day",
        color="conversations",
        color_continuous_scale=[[0, "#1E293B"], [1, BRAND]],
    )
    fig.update_layout(**PLOT_THEME, coloraxis_showscale=False)
    return fig


def chart_resolution_intent(df):
    data = resolution_by_intent(df)
    fig = px.bar(
        data.sort_values("resolution_rate"),
        x="resolution_rate", y="intent",
        orientation="h",
        title="Resolution Rate by Intent (%)",
        color="resolution_rate",
        color_continuous_scale=[[0, DANGER], [0.5, WARNING], [1, SUCCESS]],
        text="resolution_rate",
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(**PLOT_THEME, coloraxis_showscale=False)
    return fig


def chart_response_time(df):
    data = avg_response_time_by_intent(df)
    fig = px.bar(
        data,
        x="intent", y="avg_response_time_ms",
        title="Avg Response Time by Intent (ms)",
        color="avg_response_time_ms",
        color_continuous_scale=[[0, SUCCESS], [0.5, WARNING], [1, DANGER]],
        text="avg_response_time_ms",
    )
    fig.update_traces(texttemplate="%{text:.0f}ms", textposition="outside")
    fig.update_layout(**PLOT_THEME, coloraxis_showscale=False, xaxis_tickangle=-35)
    return fig


def chart_sentiment_trend(df):
    data = sentiment_trend(df)
    colours = {"positive": SUCCESS, "neutral": NEUTRAL, "negative": DANGER}
    fig = go.Figure()
    for col in ["positive", "neutral", "negative"]:
        if col in data.columns:
            fig.add_trace(go.Scatter(
                x=data["date"], y=data[col], name=col.title(),
                mode="lines+markers",
                line=dict(color=colours[col], width=2),
                fill="tozeroy", fillcolor=colours[col].replace(")", ",0.1)").replace("rgb", "rgba")
                    if colours[col].startswith("rgb") else hex_to_rgba(colours[col]),
            ))
    fig.update_layout(title="Sentiment Trend Over Time", **PLOT_THEME,
                      legend=dict(orientation="h", y=1.1))
    return fig


def chart_channel_perf(df):
    data = channel_performance(df)
    fig = make_subplots(rows=1, cols=3,
                        subplot_titles=["Conversations", "Resolution Rate (%)", "Avg Rating"])

    fig.add_trace(go.Bar(
        x=data["channel"], y=data["conversations"],
        marker_color=BRAND, showlegend=False,
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=data["channel"], y=data["resolution_rate"],
        marker_color=SUCCESS, showlegend=False,
    ), row=1, col=2)

    fig.add_trace(go.Bar(
        x=data["channel"], y=data["avg_rating"],
        marker_color=WARNING, showlegend=False,
    ), row=1, col=3)

    fig.update_layout(title="Channel Performance", **PLOT_THEME)
    return fig


def chart_handoff(df):
    data = handoff_by_intent(df)
    fig = px.bar(
        data.sort_values("handoff_rate", ascending=False),
        x="intent", y="handoff_rate",
        title="Agent Handoff Rate by Intent (%)",
        color="handoff_rate",
        color_continuous_scale=[[0, SUCCESS], [1, DANGER]],
        text="handoff_rate",
    )
    fig.update_traces(texttemplate="%{text}%", textposition="outside")
    fig.update_layout(**PLOT_THEME, coloraxis_showscale=False, xaxis_tickangle=-35)
    return fig


def chart_ratings(df):
    data = rating_distribution(df)
    colours = {1: DANGER, 2: "#F97316", 3: WARNING, 4: "#84CC16", 5: SUCCESS}
    fig = px.bar(
        data, x="user_rating", y="count",
        title="User Rating Distribution",
        color="user_rating",
        color_discrete_map=colours,
        text="count",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(**PLOT_THEME, showlegend=False, xaxis=dict(tickvals=[1, 2, 3, 4, 5]))
    return fig


def chart_intent_pie(df):
    data = df["intent"].value_counts().reset_index()
    data.columns = ["intent", "count"]
    fig = px.pie(
        data, names="intent", values="count",
        title="Intent Distribution",
        color_discrete_sequence=px.colors.sequential.Plasma_r,
        hole=0.4,
    )
    fig.update_layout(**PLOT_THEME)
    return fig


def chart_sentiment_donut(df):
    data = df["sentiment"].value_counts().reset_index()
    data.columns = ["sentiment", "count"]
    fig = px.pie(
        data, names="sentiment", values="count",
        title="Sentiment Breakdown",
        color="sentiment",
        color_discrete_map={
            "positive": SUCCESS,
            "neutral": NEUTRAL,
            "negative": DANGER,
        },
        hole=0.5,
    )
    fig.update_layout(**PLOT_THEME)
    return fig


def chart_response_histogram(df):
    fig = px.histogram(
        df, x="response_time_ms",
        nbins=40,
        title="Response Time Distribution",
        color_discrete_sequence=[BRAND],
    )
    fig.update_layout(**PLOT_THEME)
    return fig


# PAGE SECTIONS
def render_kpi_section(kpis: dict):
    section("📊 Key Performance Indicators")
    r1 = st.columns(4)
    r1[0].metric("💬 Total Conversations",  kpis["total_conversations"])
    r1[1].metric("👤 Unique Users",          kpis["unique_users"])
    r1[2].metric("✅ Resolution Rate",       f"{kpis['resolution_rate']}%")
    r1[3].metric("🤝 Agent Handoff Rate",    f"{kpis['agent_handoff_rate']}%")

    r2 = st.columns(4)
    r2[0].metric("⚡ Avg Response Time",     f"{kpis['avg_response_time_ms']} ms")
    r2[1].metric("⏱ Avg Session Duration",   f"{kpis['avg_session_duration_sec']} s")
    r2[2].metric("💬 Avg Messages / Conv",    kpis["avg_messages_per_conv"])
    r2[3].metric("⭐ Avg User Rating",        f"{kpis['avg_user_rating']} / 5")

    r3 = st.columns(4)
    r3[0].metric("😊 Positive Sentiment",   f"{kpis['pct_positive']}%")
    r3[1].metric("😐 Neutral Sentiment",    f"{kpis['pct_neutral']}%")
    r3[2].metric("😟 Negative Sentiment",   f"{kpis['pct_negative']}%")


def render_volume_section(df):
    section("📈 Conversation Volume")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(chart_daily_volume(df), width='stretch')
    with c2:
        st.plotly_chart(chart_hourly(df), width='stretch')


def render_resolution_section(df):
    section("✅ Resolution & Escalation")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_resolution_intent(df), width='stretch')
    with c2:
        st.plotly_chart(chart_handoff(df), width='stretch')


def render_performance_section(df):
    section("⚡ Response Time Performance")
    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_response_time(df), width='stretch')
    with c2:
        st.plotly_chart(chart_response_histogram(df), width='stretch')


def render_sentiment_section(df):
    section("💬 Sentiment Analysis")
    c1, c2 = st.columns([2, 1])
    with c1:
        st.plotly_chart(chart_sentiment_trend(df), width='stretch')
    with c2:
        st.plotly_chart(chart_sentiment_donut(df), width='stretch')


def render_business_section(df):
    section("📦 Business Metrics")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.plotly_chart(chart_channel_perf(df), width='stretch')
    with c2:
        st.plotly_chart(chart_intent_pie(df), width='stretch')
    with c3:
        st.plotly_chart(chart_ratings(df), width='stretch')


def render_raw_data(df):
    with st.expander("🗃 View Filtered Raw Data", expanded=False):
        st.dataframe(
            df.sort_values("timestamp", ascending=False).reset_index(drop=True),
            width='stretch',
            height=400,
        )
        csv = df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇ Download Filtered CSV",
            data=csv,
            file_name="filtered_chatbot_logs.csv",
            mime="text/csv",
        )


# MAIN
def main():
    # Custom CSS
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');
        html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        [data-testid="metric-container"] {
            background: #1E293B;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 16px 20px;
        }
        [data-testid="metric-container"] label { color: #94A3B8; font-size: 13px; }
        [data-testid="stMetricValue"] { color: #F1F5F9; font-size: 26px; font-weight: 700; }
        .stDownloadButton button {
            background: #6C63FF;
            color: white;
            border: none;
            border-radius: 8px;
        }
    </style>
    """, unsafe_allow_html=True)

    # Load
    df_full = get_data("chatbot_logs.csv")

    # Sidebar
    start, end, channel, intent, sentiment = sidebar_filters(df_full)
    df = apply_filters(df_full, start, end, channel, intent, sentiment)

    if df.empty:
        st.warning("⚠️ No data matches the selected filters. Please adjust your selection.")
        return

    kpis = get_kpis(df)

    # Header
    st.title("🤖 Chatbot Analytics Dashboard")
    st.caption(f"Showing **{len(df):,}** conversation(s) from **{start}** to **{end}**")
    st.markdown("---")

    # Pages via tabs
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 KPIs", "📈 Volume", "✅ Resolution", "💬 Sentiment", "📦 Business"
    ])

    with tab1:
        render_kpi_section(kpis)
        render_raw_data(df)

    with tab2:
        render_volume_section(df)

    with tab3:
        render_resolution_section(df)
        render_performance_section(df)

    with tab4:
        render_sentiment_section(df)

    with tab5:
        render_business_section(df)


if __name__ == "__main__":
    main()