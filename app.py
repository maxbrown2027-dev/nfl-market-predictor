
import streamlit as st
import pandas as pd
import altair as alt
from pathlib import Path

st.set_page_config(
    page_title="NFL Market Predictor",
    page_icon="🏈",
    layout="wide"
)

# Load combined model predictions
data_path = Path(__file__).parent / "nfl_upcoming_predictions.csv"
df = pd.read_csv(data_path)

st.title("🏈 NFL Market Predictor")

st.caption(
    "Machine learning predictions for NFL moneyline, "
    "point spread, and over/under markets."
)

# Sidebar
st.sidebar.header("Game Selection")

st.sidebar.write(
    f"Season: {df['season'].iloc[0]}"
)

st.sidebar.write(
    f"Week: {df['week'].iloc[0]}"
)

selected = st.sidebar.selectbox(
    "Select a matchup",
    df["matchup"]
)

game = df[df["matchup"] == selected].iloc[0]

away = game["away_team"]
home = game["home_team"]

st.header(f"{away} @ {home}")
st.caption(f"Game date: {game['gameday']}")

st.divider()

# MONEYLINE MODEL
st.subheader("01 | Moneyline Predictions")

c1, c2, c3 = st.columns(3)

c1.metric(
    f"{away} Win Probability",
    f"{game['prob_away_win']:.1%}",
    f"{-game['moneyline_edge'] * 100:+.1f} pp vs market"
)

c2.metric(
    f"{home} Win Probability",
    f"{game['prob_home_win']:.1%}",
    f"{game['moneyline_edge'] * 100:+.1f} pp vs market"
)

c3.metric(
    "Predicted Winner",
    game["moneyline_winner"]
)

moneyline_chart = pd.DataFrame({
    "Team": [away, away, home, home],
    "Source": [
        "Our Model", "Market",
        "Our Model", "Market"
    ],
    "Probability": [
        game["prob_away_win"],
        game["market_away_prob"],
        game["prob_home_win"],
        game["market_home_prob"]
    ]
})

chart = alt.Chart(moneyline_chart).mark_bar().encode(
    x=alt.X("Team:N", title=None),
    xOffset="Source:N",
    y=alt.Y(
        "Probability:Q",
        title="Win Probability",
        scale=alt.Scale(domain=[0, 1]),
        axis=alt.Axis(format="%")
    ),
    color=alt.Color(
        "Source:N",
        scale=alt.Scale(
            domain=["Market", "Our Model"],
            range=["#8CCBFF", "#0866C6"]
        ),
        legend=alt.Legend(title=None)
    ),
    tooltip=[
        "Team",
        "Source",
        alt.Tooltip("Probability:Q", format=".1%")
    ]
).properties(height=400)

st.altair_chart(chart, use_container_width=True)

st.bar_chart(moneyline_chart)

st.caption("Win probabilities are conditional on no tie.")

st.divider()

# POINT SPREAD MODEL
st.subheader("02 | Point Spread Predictions")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Market Spread",
    f"{home} {-game['spread_line']:+.1f}"
)

c2.metric(
    "Model Spread",
    f"{home} {-game['predicted_margin']:+.2f}"
)

c3.metric(
    "Home Margin Edge",
    f"{game['spread_edge']:+.2f} pts"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    f"{away} Cover Probability",
    f"{game['prob_away_cover']:.1%}"
)

c2.metric(
    f"{home} Cover Probability",
    f"{game['prob_home_cover']:.1%}"
)

c3.metric(
    "Push Probability",
    f"{game['prob_spread_push']:.1%}"
)

st.progress(float(game["prob_home_cover"]))

st.caption(
    f"Predicted outright winner from spread model: "
    f"{game['spread_predicted_winner']}"
)

st.divider()

# OVER/UNDER MODEL
st.subheader("03 | Over/Under Predictions")

c1, c2, c3 = st.columns(3)

c1.metric(
    "Market Total",
    f"{game['total_line']:.1f}"
)

c2.metric(
    "Predicted Total",
    f"{game['predicted_total']:.2f}"
)

c3.metric(
    "Total Difference",
    f"{game['total_edge']:+.2f} pts"
)

c1, c2, c3 = st.columns(3)

c1.metric(
    "Over Probability",
    f"{game['prob_over']:.1%}"
)

c2.metric(
    "Under Probability",
    f"{game['prob_under']:.1%}"
)

c3.metric(
    "Push Probability",
    f"{game['prob_push']:.1%}"
)

st.progress(float(game["prob_over"]))

st.divider()

# ALL MATCHUPS
with st.expander("View All Upcoming Matchups"):

    overview = df[[
        "matchup",
        "moneyline_winner",
        "prob_home_win",
        "spread_line",
        "predicted_margin",
        "total_line",
        "predicted_total",
        "prob_over"
    ]].copy()

    st.dataframe(
        overview.round(3),
        use_container_width=True,
        hide_index=True
    )

# Model transparency
with st.expander("About Our Predictive Models"):

    st.markdown("""
    **Moneyline:** Logistic regression using historical
    team performance and player-related information.

    **Point Spread:** Market-informed linear regression
    using historical team performance and market spreads.

    **Over/Under:** Linear regression using the market
    total as its predictor.

    **Probability Estimation:** Point spread and total
    probabilities are estimated using historical
    validation residuals.
    """)

    st.caption(
        "The models are estimated separately and may disagree. "
        "A consistent advantage over the market has not been "
        "established. Cover and total probabilities have not "
        "been independently calibrated."
    )

st.caption(
    "BUSA 310 Final Project | Educational purposes only"
)
