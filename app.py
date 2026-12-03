import streamlit as st
import pandas as pd
import altair as alt
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

st.set_page_config(
    page_title="NFL Market Predictor",
    page_icon="🏈",
    layout="wide"
)

# Load upcoming model predictions
data_path = Path(__file__).parent / "nfl_upcoming_predictions.csv"
df = pd.read_csv(data_path)
df["game_date"] = pd.to_datetime(df["gameday"], errors="coerce")

# Official Week 13 kickoff times, shown in Eastern Time.
KICKOFF_TIMES_ET = {
    "2026_13_KC_LA": "8:15 PM ET",
    "2026_13_BUF_NE": "4:25 PM ET",
    "2026_13_CAR_MIN": "4:25 PM ET",
    "2026_13_CIN_CLE": "1:00 PM ET",
    "2026_13_DET_ATL": "1:00 PM ET",
    "2026_13_GB_NO": "1:00 PM ET",
    "2026_13_HOU_PIT": "8:20 PM ET",
    "2026_13_JAX_CHI": "1:00 PM ET",
    "2026_13_LAC_TB": "1:00 PM ET",
    "2026_13_MIA_DEN": "4:05 PM ET",
    "2026_13_PHI_ARI": "4:05 PM ET",
    "2026_13_SF_NYG": "1:00 PM ET",
    "2026_13_WAS_TEN": "1:00 PM ET",
    "2026_13_DAL_SEA": "8:15 PM ET",
}



# ESPN CDN logo slugs for NFL teams. LA refers to the Rams in this dataset.
TEAM_LOGO_SLUGS = {
    "ARI": "ari", "ATL": "atl", "BAL": "bal", "BUF": "buf",
    "CAR": "car", "CHI": "chi", "CIN": "cin", "CLE": "cle",
    "DAL": "dal", "DEN": "den", "DET": "det", "GB": "gb",
    "HOU": "hou", "IND": "ind", "JAX": "jax", "KC": "kc",
    "LV": "lv", "LAC": "lac", "LA": "lar", "MIA": "mia",
    "MIN": "min", "NE": "ne", "NO": "no", "NYG": "nyg",
    "NYJ": "nyj", "PHI": "phi", "PIT": "pit", "SF": "sf",
    "SEA": "sea", "TB": "tb", "TEN": "ten", "WAS": "wsh"
}


def team_logo_url(team):
    """Return the ESPN-hosted logo URL for a team abbreviation."""
    slug = TEAM_LOGO_SLUGS.get(str(team).upper())
    if not slug:
        return None
    return f"https://a.espncdn.com/i/teamlogos/nfl/500/{slug}.png"


def show_team(team, width=58):
    """Display a team logo and abbreviation together."""
    logo = team_logo_url(team)
    if logo:
        st.image(logo, width=width)
    st.markdown(f"**{team}**")


# Keep the selected game when Streamlit reruns the app.
if "selected_game_id" not in st.session_state:
    st.session_state.selected_game_id = None


def render_model_performance():
    """Show historical validation results currently documented for the project."""
    st.subheader("Model Performance")
    st.caption(
        "Historical evaluation results from the project's completed backtests. "
        "These are not guarantees of future performance."
    )

    st.markdown("#### Point spread model")
    c1, c2, c3 = st.columns(3)
    c1.metric("2024–2025 Model MAE", "9.651 pts")
    c2.metric("2024–2025 Market MAE", "9.692 pts")
    c3.metric("Model improvement", "0.041 pts")

    c1, c2, c3 = st.columns(3)
    c1.metric("2026 Holdout Model MAE", "9.559 pts")
    c2.metric("2026 Holdout Market MAE", "9.469 pts")
    c3.metric("Model vs. market", "0.090 pts worse")

    st.markdown("#### 2026 against-the-spread results")
    ats = pd.DataFrame({
        "Selection threshold": ["All model edges", "Edge ≥ 1 point", "Edge ≥ 2 points"],
        "Record": ["76–79–6", "19–21–4", "0–2–0"],
        "Win rate": ["49.0%", "47.5%", "0.0%"]
    })
    st.dataframe(ats, hide_index=True, use_container_width=True)

    st.info(
        "The 2026 holdout results did not show an advantage over the market. "
        "Moneyline and over/under historical evaluation metrics are not currently "
        "included in this app's repository, so they are not reported here."
    )

    st.markdown("#### What these metrics mean")
    st.markdown(
        "- **MAE (Mean Absolute Error):** average absolute difference between "
        "the predicted point margin and the actual margin; lower is better.\n"
        "- **Market MAE:** the same error calculation using the sportsbook spread.\n"
        "- **ATS record:** wins–losses–pushes against the spread in the 2026 holdout."
    )


def render_best_edges():
    """Highlight the largest model-versus-market differences in upcoming games."""
    st.subheader("Best Model Edges")
    st.caption(
        "Largest differences between our model and the market. These are model "
        "disagreements, not confirmed betting advantages."
    )

    sections = st.columns(3)
    edge_specs = [
        ("Moneyline", "moneyline_edge", "pp"),
        ("Point spread", "spread_edge", "pts"),
        ("Over / under", "total_edge", "pts")
    ]

    for col, (label, field, unit) in zip(sections, edge_specs):
        with col:
            st.markdown(f"**{label}**")
            ranked = df.copy()
            ranked["edge_size"] = ranked[field].abs()
            ranked = ranked.sort_values("edge_size", ascending=False).head(3)

            for _, row in ranked.iterrows():
                if field == "moneyline_edge":
                    side = row["home_team"] if row[field] >= 0 else row["away_team"]
                    amount = f"{row['edge_size']:.1%}"
                    note = f"Model favors {side} vs. market"
                elif field == "spread_edge":
                    amount = f"{row['edge_size']:.2f} {unit}"
                    note = "Model vs. market margin difference"
                else:
                    side = "Over" if row[field] > 0 else "Under"
                    amount = f"{row['edge_size']:.2f} {unit}"
                    note = f"Model leans {side}"
                st.markdown(f"**{row['matchup']}** · {amount}")
                st.caption(note)


def render_live_market_challenge():
    """Automatically advancing play-by-play market with live virtual cash-out."""
    import random
    import math

    st.title("🏈 Live NFL Market Challenge")
    st.caption("CLASSROOM DEMO • VIRTUAL CREDITS ONLY • SIMULATED PLAYS")

    defaults = {
        "challenge_wagers": [], "challenge_state": None,
        "challenge_autoplay": False
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value

    games = df.copy()
    labels = {row["game_id"]: f'{row["away_team"]} @ {row["home_team"]}' for _, row in games.iterrows()}
    selected_id = st.selectbox("Choose the matchup", list(labels), format_func=lambda x: labels[x], disabled=st.session_state.challenge_state is not None)
    game = df[df["game_id"] == selected_id].iloc[0]
    away, home = game["away_team"], game["home_team"]

    if st.session_state.challenge_state is None:
        a, mid, h = st.columns([1, 0.3, 1])
        with a:
            show_team(away, 90)
        with mid:
            st.markdown("## @")
        with h:
            show_team(home, 90)

        st.markdown("### 1. Take virtual moneyline positions")
        st.caption("Enter classmates' picks before kickoff. Positions can be cashed out while the game runs.")
        participant = st.text_input("Participant / team name", key="challenge_participant")
        pick = st.selectbox("Who will win?", [f"{away} wins", f"{home} wins"])
        stake = st.number_input("Virtual wager (credits)", min_value=10, max_value=1000, value=100, step=10)
        if st.button("Add virtual position", type="primary", use_container_width=True):
            if not participant.strip():
                st.warning("Enter a participant or team name first.")
            else:
                p_home = float(game["prob_home_win"])
                entry_p = p_home if pick == f"{home} wins" else 1 - p_home
                st.session_state.challenge_wagers.append({
                    "Participant": participant.strip(), "Pick": pick,
                    "Stake": int(stake), "Entry probability": max(0.01, min(0.99, entry_p)),
                    "Status": "OPEN", "Cash-out": None
                })
                st.rerun()

        if st.session_state.challenge_wagers:
            st.markdown("### Class positions")
            st.dataframe(pd.DataFrame(st.session_state.challenge_wagers)[["Participant", "Pick", "Stake", "Status"]], hide_index=True, use_container_width=True)
        if st.button("🏁 Start game — auto-play", type="primary", use_container_width=True):
            st.session_state.challenge_state = {
                "quarter": 1, "seconds": 900, "home_score": 0, "away_score": 0,
                "home_possession": random.choice([True, False]), "plays": 0,
                "done": False, "home_win_prob": float(game["prob_home_win"]),
                "last_play": "Kickoff! The simulated game is underway."
            }
            st.session_state.challenge_autoplay = True
            st.rerun()
        st.caption("Fast classroom mode: the game runs for about 2 minutes with roughly 25 simulated plays. Simulation is illustrative, not a real NFL game or trained play-by-play forecast.")
        return

    state = st.session_state.challenge_state

    def advance_play():
        rng = random.Random()
        offense_home = state["home_possession"]
        roll = rng.random()
        points = 0
        if roll < 0.055:
            points, event = 7, "Touchdown! Extra point is good."
        elif roll < 0.085:
            points, event = 3, "Field goal is good."
        elif roll < 0.105:
            event = "Turnover! Possession changes."
            state["home_possession"] = not offense_home
        elif roll < 0.13:
            points, event = 2, "Safety! Two points scored."
        else:
            event = rng.choice([
                "Short gain up the middle.", "Pass complete for a first down.",
                "Incomplete pass.", "Tackle for loss.", "Long pass completion!",
                "Run stopped after a short gain.", "Pass defended."
            ])
        if points:
            if offense_home:
                state["home_score"] += points
            else:
                state["away_score"] += points
            state["home_possession"] = not offense_home
        elif roll >= 0.13 and rng.random() < 0.28:
            state["home_possession"] = not offense_home

        state["seconds"] -= rng.randint(130, 160)
        state["plays"] += 1
        while state["seconds"] <= 0 and state["quarter"] < 4:
            state["quarter"] += 1
            state["seconds"] += 900
            event += f' End of quarter — Q{state["quarter"]} begins.'
        if state["seconds"] <= 0 and state["quarter"] == 4:
            state["seconds"], state["done"] = 0, True

        margin = state["home_score"] - state["away_score"]
        remaining = max(0, (state["quarter"] - 1) * 900 + state["seconds"])
        fraction = remaining / 3600
        projected_margin = margin + float(game["predicted_margin"]) * fraction
        uncertainty = max(1.5, 13.0 * math.sqrt(max(0.015, fraction)))
        z = projected_margin / (uncertainty * math.sqrt(2))
        state["home_win_prob"] = max(0.01, min(0.99, 0.5 * (1 + math.erf(z))))
        if state["done"]:
            state["home_win_prob"] = 1.0 if margin > 0 else 0.0 if margin < 0 else 0.5
        state["last_play"] = f'Play {state["plays"]}: {event}'
        st.session_state.challenge_state = state

    @st.fragment(run_every="2s" if st.session_state.challenge_autoplay and not state["done"] else None)
    def live_game_panel():
        current = st.session_state.challenge_state
        if st.session_state.challenge_autoplay and not current["done"]:
            advance_play()
            current = st.session_state.challenge_state

        st.markdown("### Live game")
        left, center, right = st.columns([1, 1, 1])
        left.metric(away, current["away_score"])
        center.metric("Game clock", "FINAL" if current["done"] else f'Q{current["quarter"]} · {current["seconds"]//60:02d}:{current["seconds"]%60:02d}')
        right.metric(home, current["home_score"])

        p_home = float(current["home_win_prob"])
        p_away = 1 - p_home
        st.markdown("### Live win market")
        m1, m2 = st.columns(2)
        m1.metric(f"{home} win probability", f"{p_home:.1%}")
        m2.metric(f"{away} win probability", f"{p_away:.1%}")
        st.progress(max(0.0, min(1.0, p_home)))
        st.caption("Probabilities update after each simulated play using the score, time remaining, and a simplified illustrative model.")
        st.info(current["last_play"])

        st.markdown("### Open positions & cash out")
        for i, wager in enumerate(st.session_state.challenge_wagers):
            if wager["Status"] == "OPEN":
                side_p = p_home if wager["Pick"] == f"{home} wins" else p_away
                cash_value = max(0, int(round(wager["Stake"] * side_p / wager["Entry probability"])))
                c1, c2, c3, c4 = st.columns([1.4, 1.0, 1, 1])
                c1.write(f'**{wager["Participant"]}** · {wager["Pick"]}')
                c2.write(f'Stake: {wager["Stake"]:,}')
                c3.write(f'Cash-out: **{cash_value:,}**')
                if c4.button("Cash out", key=f"cashout_{i}", disabled=current["done"]):
                    wager["Status"] = "CASHED OUT"
                    wager["Cash-out"] = cash_value
                    st.rerun()
            else:
                st.write(f'**{wager["Participant"]}** · {wager["Pick"]} — {wager["Status"]}: {wager["Cash-out"]:,} credits')

        if not current["done"]:
            if st.button("⏸ Pause game", use_container_width=True):
                st.session_state.challenge_autoplay = False
                st.rerun()
            if not st.session_state.challenge_autoplay:
                if st.button("▶ Resume auto-play", type="primary", use_container_width=True):
                    st.session_state.challenge_autoplay = True
                    st.rerun()
        else:
            st.session_state.challenge_autoplay = False
            st.success("Final whistle — simulated game complete.")
            for wager in st.session_state.challenge_wagers:
                if wager["Status"] == "OPEN":
                    won = (wager["Pick"] == f"{home} wins" and current["home_score"] > current["away_score"]) or (wager["Pick"] == f"{away} wins" and current["away_score"] > current["home_score"])
                    push = current["home_score"] == current["away_score"]
                    wager["Status"] = "WON" if won else "PUSH" if push else "LOST"
                    wager["Cash-out"] = int(round(wager["Stake"] / wager["Entry probability"])) if won else wager["Stake"] if push else 0
            st.markdown("### 🏆 Final leaderboard")
            if st.session_state.challenge_wagers:
                board = pd.DataFrame(st.session_state.challenge_wagers)
                st.dataframe(board[["Participant", "Pick", "Stake", "Status", "Cash-out"]].sort_values("Cash-out", ascending=False), hide_index=True, use_container_width=True)
            st.subheader(f'Final: {away} {current["away_score"]} – {home} {current["home_score"]}')

    live_game_panel()

    if st.button("↻ Reset challenge"):
        st.session_state.challenge_wagers = []
        st.session_state.challenge_state = None
        st.session_state.challenge_autoplay = False
        st.rerun()


def render_matchup_schedule():
    """Landing page: show every upcoming game, grouped by date."""
    st.title("🏈 NFL Market Predictor")
    st.caption(
        "Select an upcoming matchup to explore our moneyline, "
        "point spread, and over/under predictions."
    )

    page = st.radio(
        "Website section",
        ["Matchups", "Model Performance", "Live Market Challenge"],
        horizontal=True,
        label_visibility="collapsed"
    )
    if page == "Model Performance":
        render_model_performance()
        return
    if page == "Live Market Challenge":
        render_live_market_challenge()
        return

    now_et = datetime.now(ZoneInfo("America/New_York"))
    st.caption(f"Page refreshed: {now_et.strftime('%b %-d, %Y at %-I:%M %p ET')}")

    render_best_edges()

    top_left, top_right = st.columns([3, 1])
    with top_left:
        st.subheader("Upcoming Matchups")
    with top_right:
        st.metric("Games Available", len(df))

    # Sort games chronologically within each date: earliest kickoff first.
    schedule = df.copy()
    schedule["kickoff_minutes"] = (
        schedule["game_id"]
        .map(KICKOFF_TIMES_ET)
        .str.replace(" ET", "", regex=False)
        .pipe(pd.to_datetime, format="%I:%M %p", errors="coerce")
        .dt.hour.mul(60)
        .add(
            schedule["game_id"]
            .map(KICKOFF_TIMES_ET)
            .str.replace(" ET", "", regex=False)
            .pipe(pd.to_datetime, format="%I:%M %p", errors="coerce")
            .dt.minute
        )
    )
    schedule = schedule.sort_values(
        ["game_date", "kickoff_minutes", "away_team", "home_team"],
        na_position="last"
    )

    for game_date, games in schedule.groupby("game_date", dropna=False, sort=True):
        date_label = (
            game_date.strftime("%A, %B %-d, %Y")
            if pd.notna(game_date)
            else "Date to be announced"
        )
        st.markdown(f"### {date_label}")

        for _, game in games.iterrows():
            with st.container(border=True):
                left, middle, right = st.columns([2.2, 1.5, 1])

                with left:
                    kickoff = KICKOFF_TIMES_ET.get(game["game_id"], "Time TBA")
                    st.caption(f"🕒 Kickoff: **{kickoff}**")
                    away_col, at_col, home_col = st.columns([1, 1, 1], gap="large")
                    with away_col:
                        show_team(game["away_team"], width=58)
                    with at_col:
                        st.markdown(
                            "<div style='text-align:center; padding-top:18px; "
                            "font-size:28px; font-weight:700;'>@</div>",
                            unsafe_allow_html=True
                        )
                    with home_col:
                        show_team(game["home_team"], width=58)

                with middle:
                    st.markdown(
                        f"**Spread:** {game['away_team']} "
                        f"{game['spread_line']:+.1f}"
                    )
                    st.markdown(f"**Over/Under:** {game['total_line']:.1f}")
                    st.caption(
                        f"Model pick: {game['moneyline_winner']}"
                    )

                with right:
                    if st.button(
                        "View Predictions →",
                        key=f"open_{game['game_id']}",
                        use_container_width=True
                    ):
                        st.session_state.selected_game_id = game["game_id"]
                        st.rerun()

        st.write("")


def render_game_detail(game):
    """Detailed prediction page for the selected matchup."""
    if st.button("← Back to All Matchups"):
        st.session_state.selected_game_id = None
        st.rerun()

    away = game["away_team"]
    home = game["home_team"]

    st.subheader("Matchup")
    kickoff = KICKOFF_TIMES_ET.get(game["game_id"], "Time TBA")
    st.caption(f"🕒 Kickoff: **{kickoff}**")
    away_col, at_col, home_col = st.columns([1, 1, 1], gap="large")
    with away_col:
        show_team(away, width=100)
    with at_col:
        st.markdown(
            "<div style='text-align:center; padding-top:30px; "
            "font-size:36px; font-weight:700;'>@</div>",
            unsafe_allow_html=True
        )
    with home_col:
        show_team(home, width=100)

    date_label = (
        game["game_date"].strftime("%A, %B %-d, %Y")
        if pd.notna(game["game_date"])
        else "Date to be announced"
    )
    st.caption(f"Week {game['week']}  |  {date_label}")

    st.markdown("#### Quick interpretation")
    ml_side = home if game["moneyline_edge"] >= 0 else away
    total_side = "Over" if game["total_edge"] >= 0 else "Under"
    explain1, explain2, explain3 = st.columns(3)
    explain1.metric("Model moneyline lean", ml_side, f"{abs(game['moneyline_edge']):.1%} vs market")
    explain2.metric("Spread difference", f"{abs(game['spread_edge']):.2f} pts")
    explain3.metric("Total lean", total_side, f"{abs(game['total_edge']):.2f} pts vs market")
    st.caption(
        "These values describe model-versus-market differences, not guaranteed "
        "outcomes or independently verified betting edges."
    )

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
    c3.metric("Predicted Winner", game["moneyline_winner"])

    moneyline_chart = pd.DataFrame({
        "Team": [away, away, home, home],
        "Source": ["Our Model", "Market", "Our Model", "Market"],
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
    st.caption("Win probabilities are conditional on no tie.")

    st.divider()

    # POINT SPREAD MODEL
    st.subheader("02 | Point Spread Predictions")

    c1, c2, c3 = st.columns(3)
    c1.metric("Market Spread", f"{home} {-game['spread_line']:+.1f}")
    c2.metric("Model Spread", f"{home} {-game['predicted_margin']:+.2f}")
    c3.metric("Home Margin Edge", f"{game['spread_edge']:+.2f} pts")

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{away} Cover Probability", f"{game['prob_away_cover']:.1%}")
    c2.metric(f"{home} Cover Probability", f"{game['prob_home_cover']:.1%}")
    c3.metric("Push Probability", f"{game['prob_spread_push']:.1%}")

    st.progress(float(game["prob_home_cover"]))
    st.caption(
        f"Predicted outright winner from spread model: "
        f"{game['spread_predicted_winner']}"
    )

    st.divider()

    # OVER/UNDER MODEL
    st.subheader("03 | Over/Under Predictions")

    c1, c2, c3 = st.columns(3)
    c1.metric("Market Total", f"{game['total_line']:.1f}")
    c2.metric("Predicted Total", f"{game['predicted_total']:.2f}")
    c3.metric("Total Difference", f"{game['total_edge']:+.2f} pts")

    c1, c2, c3 = st.columns(3)
    c1.metric("Over Probability", f"{game['prob_over']:.1%}")
    c2.metric("Under Probability", f"{game['prob_under']:.1%}")
    c3.metric("Push Probability", f"{game['prob_push']:.1%}")

    st.progress(float(game["prob_over"]))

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
        st.markdown("""
        **How to read the predictions**

        - **Moneyline probability** estimates the chance each team wins.
        - **Point spread** estimates the expected scoring margin; compare it
          with the listed market spread.
        - **Over/under total** estimates combined points; compare it with the
          sportsbook total.
        - **Model edge** is the numerical difference between the model estimate
          and the market number. A larger difference means more disagreement,
          not necessarily a more accurate prediction.

        **Important limitations**

        The models are estimated separately and may disagree. A consistent
        advantage over the market has not been established. Cover and total
        probabilities have not been independently calibrated. Predictions
        depend on the quality and freshness of the underlying data.
        """)

    st.caption("BUSA 310 Final Project | Educational purposes only")


# Route the user to either the schedule or the selected game's analysis.
if st.session_state.selected_game_id is None:
    render_matchup_schedule()
else:
    selected_rows = df[df["game_id"] == st.session_state.selected_game_id]
    if selected_rows.empty:
        st.session_state.selected_game_id = None
        st.rerun()
    render_game_detail(selected_rows.iloc[0])

