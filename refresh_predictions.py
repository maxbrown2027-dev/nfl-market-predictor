
# NFL Market Predictor
# Automated Prediction Refresh System

from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np
import joblib
import nflreadpy as nfl
import sklearn

BASE_DIR = Path(__file__).resolve().parent

def load_models():
    models = {}

    for name in ['moneyline', 'point_spread', 'over_under']:
        models[name] = {
            'model': joblib.load(
                BASE_DIR / f'nfl_{name}_model.pkl'
            ),
            'features': joblib.load(
                BASE_DIR / f'nfl_{name}_features.pkl'
            )
        }

        if name != 'moneyline':
            models[name]['residuals'] = joblib.load(
                BASE_DIR / f'nfl_{name}_residuals.pkl'
            )

        print(f"{name}: Loaded successfully")

    return models


import time

def download_with_retry(func, *args, **kwargs):

    for attempt in range(1, 6):

        try:
            return func(*args, **kwargs)

        except Exception as e:

            print(f"Download attempt {attempt}/5 failed: {e}")

            if attempt == 5:
                raise

            wait = 5 * attempt
            print(f"Retrying in {wait} seconds...")
            time.sleep(wait)


def load_nfl_data():
    current_year = datetime.now(timezone.utc).year
    seasons = list(range(2012, current_year + 1))

    print("\nDownloading NFL schedule data...")
    sched = download_with_retry(nfl.load_schedules, seasons).to_pandas()

    print("Downloading play-by-play data...")

    cols = [
        'game_id', 'posteam', 'defteam',
        'play_type', 'epa', 'success',
        'pass', 'qb_dropback', 'qb_epa',
        'passer_player_id'
    ]

    pbp = pd.concat([
        download_with_retry(nfl.load_pbp, [season]).select(cols).to_pandas()
        for season in seasons
    ], ignore_index=True)

    print("Downloading player snap counts...")
    snaps = download_with_retry(nfl.load_snap_counts, seasons).to_pandas()

    print("Downloading injury reports...")
    inj = download_with_retry(nfl.load_injuries, [current_year]).to_pandas()

    print("\nDATA COLLECTION COMPLETE")
    print("Schedule games:", len(sched))
    print("Play-by-play observations:", len(pbp))
    print("Snap count observations:", len(snaps))
    print("Injury report observations:", len(inj))

    return sched, pbp, snaps, inj

def build_team_stats(sched, pbp):

    print("\nCalculating team performance statistics...")

    plays = pbp[
        pbp['play_type'].isin(['pass', 'run'])
        & pbp['epa'].notna()
    ].copy()

    passes = plays[plays['pass'] == 1]

    # Offensive performance
    off = plays.groupby(['game_id', 'posteam']).agg(
        off_epa=('epa', 'mean'),
        off_sr=('success', 'mean')
    )

    off['off_pass_epa'] = passes.groupby(
        ['game_id', 'posteam']
    )['epa'].mean()

    # Defensive performance
    dfn = plays.groupby(['game_id', 'defteam']).agg(
        def_epa=('epa', 'mean'),
        def_sr=('success', 'mean')
    )

    dfn['def_pass_epa'] = passes.groupby(
        ['game_id', 'defteam']
    )['epa'].mean()

    off.index.names = ['game_id', 'team']
    dfn.index.names = ['game_id', 'team']

    eff = off.join(dfn).reset_index()

    print("Team-game observations:", len(eff))

    return eff

def build_game_features(sched, eff):

    print("\nBuilding pregame model features...")

    home = sched[
        ['game_id', 'gameday', 'home_team',
         'home_score', 'away_score']
    ].copy()

    home.columns = ['game_id', 'gameday', 'team', 'pf', 'pa']

    away = sched[
        ['game_id', 'gameday', 'away_team',
         'away_score', 'home_score']
    ].copy()

    away.columns = ['game_id', 'gameday', 'team', 'pf', 'pa']

    long = pd.concat([home, away], ignore_index=True)
    long['pt_diff'] = long['pf'] - long['pa']

    tg = long.merge(
        eff, on=['game_id', 'team'], how='left'
    ).sort_values(['team', 'gameday'])

    stats = [
        'off_epa', 'off_sr', 'off_pass_epa',
        'def_epa', 'def_sr', 'def_pass_epa',
        'pt_diff'
    ]

    # Historical performance before each game
    for c in stats:
        tg[c + '_f'] = tg.groupby('team')[c].transform(
            lambda s: s.shift(1).ewm(
                halflife=6,
                min_periods=4,
                ignore_na=True
            ).mean()
        )

    form = [c + '_f' for c in stats]

    g = sched[
        sched['game_type'].isin(
            ['REG', 'WC', 'DIV', 'CON', 'SB']
        )
    ].copy()

    # Merge home and away team features
    for side in ['home', 'away']:

        t = tg[['game_id', 'team'] + form].rename(
            columns={c: f'{side}_{c}' for c in form}
        )

        g = g.merge(
            t,
            left_on=['game_id', f'{side}_team'],
            right_on=['game_id', 'team'],
            how='left'
        ).drop(columns='team')

    # Home minus away performance differences
    for c in form:
        g['d_' + c] = g['home_' + c] - g['away_' + c]

    g['rest_diff'] = (
        g['home_rest'] - g['away_rest']
    ).clip(-7, 7)

    g['home_field'] = (
        g['location'] == 'Home'
    ).astype(int)

    print("Game observations:", len(g))

    return g

def select_upcoming_games(g):

    now = pd.Timestamp.now(tz='UTC')

    games = g.copy()

    games['kickoff'] = pd.to_datetime(
        games['gameday'].astype(str) + ' '
        + games['gametime'].astype(str),
        errors='coerce'
    ).dt.tz_localize(
        'America/New_York',
        ambiguous='NaT',
        nonexistent='NaT'
    ).dt.tz_convert('UTC')

    upcoming = games[
        (games['result'].isna())
        & (games['kickoff'] > now)
    ].copy()

    if upcoming.empty:
        raise ValueError("No upcoming games found.")

    upcoming = upcoming.sort_values('kickoff')

    next_season = upcoming.iloc[0]['season']
    next_week = upcoming.iloc[0]['week']

    upcoming = upcoming[
        (upcoming['season'] == next_season)
        & (upcoming['week'] == next_week)
    ].copy()

    print("\nUPCOMING GAMES")
    print("Season:", next_season)
    print("Week:", next_week)
    print("Games:", len(upcoming))

    return upcoming

def build_qb_features(g, sched, pbp):

    print("\nCalculating quarterback performance...")

    DECAY = 0.97
    K = 200
    PRIOR = -0.10

    db = pbp[
        (pbp['qb_dropback'] == 1)
        & pbp['passer_player_id'].notna()
        & pbp['qb_epa'].notna()
    ].copy()

    qg = (
        db.groupby(['passer_player_id', 'game_id'])
        .agg(
            epa=('qb_epa', 'sum'),
            n=('qb_epa', 'size')
        )
        .reset_index()
        .merge(
            sched[['game_id', 'gameday']],
            on='game_id'
        )
        .sort_values(['passer_player_id', 'gameday'])
    )

    def decayed_cumsum(s):
        out = []
        acc = 0.0

        for v in s:
            acc = acc * DECAY + v
            out.append(acc)

        return pd.Series(out, index=s.index)

    qg['S_epa'] = qg.groupby(
        'passer_player_id'
    )['epa'].transform(decayed_cumsum)

    qg['S_n'] = qg.groupby(
        'passer_player_id'
    )['n'].transform(decayed_cumsum)

    qg['gameday'] = pd.to_datetime(qg['gameday'])

    g = g.copy()

    def qb_value(side):

        left = g[
            ['game_id', 'gameday', f'{side}_qb_id']
        ].rename(
            columns={f'{side}_qb_id': 'passer_player_id'}
        )

        left['gameday'] = pd.to_datetime(left['gameday'])

        left = left.dropna(
            subset=['passer_player_id']
        ).sort_values('gameday')

        m = pd.merge_asof(
            left,
            qg[
                ['passer_player_id', 'gameday',
                 'S_epa', 'S_n']
            ].sort_values('gameday'),
            on='gameday',
            by='passer_player_id',
            allow_exact_matches=False
        )

        m[['S_epa', 'S_n']] = m[
            ['S_epa', 'S_n']
        ].fillna(0)

        m['qb_value'] = (
            (m['S_epa'] + K * PRIOR)
            / (m['S_n'] + K)
        )

        return m.set_index('game_id')['qb_value']

    g['home_qb_val'] = g['game_id'].map(qb_value('home'))
    g['away_qb_val'] = g['game_id'].map(qb_value('away'))

    g['d_qb'] = g['home_qb_val'] - g['away_qb_val']

    print("Quarterback-game observations:", len(qg))

    return g, qg

def apply_injury_features(upcoming, snaps, inj):

    print("\nCalculating player injury adjustments...")

    snaps = snaps.copy()

    snaps['usage'] = snaps[
        ['offense_pct', 'defense_pct']
    ].max(axis=1)

    GROUP = {
        'T': 'OL', 'G': 'OL', 'C': 'OL',
        'OT': 'OL', 'OG': 'OL',
        'WR': 'WR_TE', 'TE': 'WR_TE',
        'DE': 'DL', 'DT': 'DL', 'NT': 'DL',
        'LB': 'LB', 'ILB': 'LB',
        'OLB': 'LB', 'MLB': 'LB',
        'CB': 'DB', 'S': 'DB',
        'FS': 'DB', 'SS': 'DB', 'DB': 'DB'
    }

    GRPS = ['OL', 'WR_TE', 'DL', 'LB', 'DB']

    snaps['grp'] = snaps['position'].map(GROUP)
    snaps = snaps[snaps['grp'].notna()]

    cur = snaps[
        snaps['season'] == snaps['season'].max()
    ]

    def expected_missing(team):

        d = cur[cur['team'] == team]

        if d.empty:
            raise ValueError(f"No snap data for {team}")

        order = d.groupby(
            'game_id'
        )['week'].first().sort_values().index

        piv = d.pivot_table(
            index='game_id',
            columns='player',
            values='usage',
            aggfunc='max'
        ).reindex(order).fillna(0)

        usual = pd.concat(
            [piv.iloc[-5:-1].mean(), piv.iloc[-1]],
            axis=1
        ).max(axis=1)

        regulars = usual[usual >= 0.5]

        team_inj = inj[inj['team'] == team]

        rep = team_inj[
            team_inj['week'] == team_inj['week'].max()
        ]

        listed_out = set(
            rep[
                rep['report_status'].isin(
                    ['Out', 'Doubtful']
                )
            ]['full_name']
        )

        grp = d.groupby('player')['grp'].agg(
            lambda s: s.mode().iloc[0]
        )

        out = [
            p for p in regulars.index
            if piv.iloc[-1][p] == 0
            or p in listed_out
        ]

        return pd.DataFrame({
            'player': out,
            'grp': [grp[p] for p in out],
            'usual_snap_pct': [regulars[p] for p in out]
        })

    adj = upcoming.copy()
    report = []

    for side in ['home', 'away']:

        for i, team in adj[f'{side}_team'].items():

            m = expected_missing(team)

            report += [
                dict(team=team, **r)
                for r in m.to_dict('records')
            ]

            for c in GRPS:
                adj.loc[i, f'{side}_miss_{c}'] = (
                    m[m['grp'] == c]['usual_snap_pct'].sum()
                )

    for c in GRPS:
        adj[f'd_miss_{c}'] = (
            adj[f'home_miss_{c}']
            - adj[f'away_miss_{c}']
        )

    print("Injury adjustments complete.")
    print("Games adjusted:", len(adj))

    return adj, pd.DataFrame(report).drop_duplicates()

def generate_moneyline_predictions(adj, models):

    print("\nGenerating moneyline predictions...")

    df = adj.copy()

    model = models['moneyline']['model']
    features = models['moneyline']['features']

    # Model probabilities
    df['prob_home_win'] = model.predict_proba(
        df[features]
    )[:, 1]

    df['prob_away_win'] = 1 - df['prob_home_win']

    # Convert market moneylines into probabilities
    def implied(ml):
        ml = ml.astype(float)

        return np.where(
            ml < 0,
            -ml / (-ml + 100),
            100 / (ml + 100)
        )

    ph = implied(df['home_moneyline'])
    pa = implied(df['away_moneyline'])

    # Remove the bookmaker's margin
    df['market_home_prob'] = ph / (ph + pa)
    df['market_away_prob'] = pa / (ph + pa)

    # Predicted winner
    df['moneyline_winner'] = np.where(
        df['prob_home_win'] >= 0.5,
        df['home_team'],
        df['away_team']
    )

    # Model probability minus market probability
    df['moneyline_edge'] = (
        df['prob_home_win']
        - df['market_home_prob']
    )

    print("Moneyline predictions generated:", len(df))

    return df

def generate_spread_predictions(df, models):

    print("\nGenerating point spread predictions...")

    df = df.copy()

    model = models['point_spread']['model']
    features = models['point_spread']['features']
    residuals = np.asarray(
        models['point_spread']['residuals']
    )

    # Predict home team scoring margin
    print("\nPOINT SPREAD INPUT DIAGNOSTICS")
    print(df[features].isna().sum())

    missing = df[features].isna().any(axis=1)

    if missing.any():
        print("\nGames with missing spread inputs:")
        print(df.loc[missing, ['game_id'] + features].to_string())
        raise ValueError("Missing point spread inputs detected.")

    df['predicted_margin'] = model.predict(df[features])

    # Difference between model and market
    df['spread_edge'] = (
        df['predicted_margin'] - df['spread_line']
    )

    # Estimate cover and push probabilities
    for i, row in df.iterrows():

        simulated_margins = np.rint(
            row['predicted_margin'] + residuals
        )

        line = row['spread_line']

        df.loc[i, 'prob_home_cover'] = np.mean(
            simulated_margins > line
        )

        df.loc[i, 'prob_away_cover'] = np.mean(
            simulated_margins < line
        )

        df.loc[i, 'prob_spread_push'] = np.mean(
            simulated_margins == line
        )

    df['spread_predicted_winner'] = np.where(
        df['predicted_margin'] >= 0,
        df['home_team'],
        df['away_team']
    )

    print("Spread predictions generated:", len(df))

    return df

def generate_total_predictions(df, models):

    print("\nGenerating over/under predictions...")

    df = df.copy()

    model = models['over_under']['model']
    features = models['over_under']['features']
    residuals = np.asarray(
        models['over_under']['residuals']
    )

    # Predict combined game score
    df['predicted_total'] = model.predict(df[features])

    # Difference between model and market
    df['total_edge'] = (
        df['predicted_total'] - df['total_line']
    )

    # Estimate over, under, and push probabilities
    for i, row in df.iterrows():

        simulated_totals = np.rint(
            row['predicted_total'] + residuals
        )

        line = row['total_line']

        df.loc[i, 'prob_over'] = np.mean(
            simulated_totals > line
        )

        df.loc[i, 'prob_under'] = np.mean(
            simulated_totals < line
        )

        df.loc[i, 'prob_push'] = np.mean(
            simulated_totals == line
        )

    print("Over/Under predictions generated:", len(df))

    return df

def validate_predictions(df):

    print("\nValidating all predictions...")

    required = [
        'game_id', 'season', 'week', 'gameday',
        'away_team', 'home_team',
        'prob_home_win', 'prob_away_win',
        'market_home_prob', 'market_away_prob',
        'moneyline_winner', 'moneyline_edge',
        'spread_line', 'predicted_margin',
        'spread_edge', 'prob_home_cover',
        'prob_away_cover', 'prob_spread_push',
        'spread_predicted_winner',
        'total_line', 'predicted_total',
        'total_edge', 'prob_over',
        'prob_under', 'prob_push'
    ]

    if df.empty:
        raise ValueError("No predictions generated.")

    if df['game_id'].duplicated().any():
        raise ValueError("Duplicate games detected.")

    if df[required].isna().any().any():

        print("\nMISSING VALUE DIAGNOSTICS")

        counts = df[required].isna().sum()
        print(counts[counts > 0])

        missing = df[required].isna().any(axis=1)

        print("\nAffected games:")
        print(df.loc[missing, required].to_string())

        raise ValueError("Missing prediction values.")

    numeric = df[required].select_dtypes(include='number')

    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError("Invalid numeric values.")

    probability_groups = [
        ['prob_home_win', 'prob_away_win'],
        ['market_home_prob', 'market_away_prob'],
        ['prob_home_cover', 'prob_away_cover',
         'prob_spread_push'],
        ['prob_over', 'prob_under', 'prob_push']
    ]

    for cols in probability_groups:

        values = df[cols]

        if ((values < 0) | (values > 1)).any().any():
            raise ValueError(
                f"Invalid probabilities: {cols}"
            )

        if not np.allclose(
            values.sum(axis=1), 1.0
        ):
            raise ValueError(
                f"Probabilities do not sum to 1: {cols}"
            )

    print("All validation checks passed.")
    print("Validated games:", len(df))
    print("Missing values: 0")
    print("Duplicate games: 0")
    print("All probability groups sum to 100%.")

    return True

def export_predictions(df, filename='nfl_upcoming_predictions.csv'):

    print("\nPreparing website prediction file...")

    df = df.copy()

    df['matchup'] = (
        df['away_team'] + ' @ ' + df['home_team']
    )

    columns = [
        'game_id', 'season', 'week', 'gameday',
        'away_team', 'home_team',
        'prob_home_win', 'prob_away_win',
        'market_home_prob', 'market_away_prob',
        'moneyline_winner', 'moneyline_edge',
        'spread_line', 'predicted_margin',
        'spread_edge', 'prob_home_cover',
        'prob_away_cover', 'prob_spread_push',
        'spread_predicted_winner',
        'total_line', 'predicted_total',
        'total_edge', 'prob_over',
        'prob_under', 'prob_push', 'matchup'
    ]

    output = df[columns].copy()

    validate_predictions(output)

    if output.isna().any().any():
        raise ValueError("Missing website data.")

    output = output.sort_values(
        ['gameday', 'away_team']
    ).reset_index(drop=True)

    path = BASE_DIR / filename
    temp_path = path.with_suffix('.tmp')

    output.to_csv(temp_path, index=False)

    temp_path.replace(path)

    print("\nEXPORT COMPLETE")
    print("File:", path.name)
    print("Games:", len(output))
    print("Columns:", len(output.columns))

    return output


def restore_market_lines(upcoming, backup_file):
    df = upcoming.copy()
    previous = pd.read_csv(backup_file)

    previous = previous.drop_duplicates("game_id")
    previous = previous.set_index("game_id")

    for col in ["spread_line", "total_line"]:
        missing = df[col].isna()
        backup = df["game_id"].map(previous[col])

        restored = missing & backup.notna()

        df.loc[restored, col] = backup.loc[restored]

        print(f"{col}: {restored.sum()} backup values used")

        if restored.any():
            print(df.loc[restored, ["game_id", col]])

        print(f"Remaining missing: {df[col].isna().sum()}")

    return df


def main():

    print("=" * 60)
    print("NFL MARKET PREDICTOR - AUTOMATIC REFRESH")
    print("Refresh time:", datetime.now(timezone.utc))
    print("=" * 60)

    # 1. Load trained models
    models = load_models()

    # 2. Download updated NFL data
    sched, pbp, snaps, inj = load_nfl_data()

    # 3. Calculate team statistics
    eff = build_team_stats(sched, pbp)

    # 4. Build pregame features
    g = build_game_features(sched, eff)

    # 5. Calculate quarterback features
    g, qg = build_qb_features(g, sched, pbp)

    # 6. Select upcoming games
    upcoming = select_upcoming_games(g)

    # Restore missing market lines
    upcoming = restore_market_lines(
        upcoming,
        BASE_DIR / "nfl_upcoming_predictions.csv"
    )

    if upcoming[["spread_line", "total_line"]].isna().any().any():
        raise ValueError("Market lines unavailable after backup.")


    # 7. Apply injury adjustments
    adj, injury_report = apply_injury_features(
        upcoming, snaps, inj
    )

    # 8. Generate all three predictions
    predictions = generate_moneyline_predictions(
        adj, models
    )

    # Restore missing market moneyline probabilities
    previous = pd.read_csv(
        BASE_DIR / "nfl_upcoming_predictions.csv"
    ).set_index("game_id")

    cols = ["market_home_prob", "market_away_prob"]

    missing = predictions[cols].isna().any(axis=1)

    backup_home = predictions["game_id"].map(
        previous["market_home_prob"]
    )

    backup_away = predictions["game_id"].map(
        previous["market_away_prob"]
    )

    restored = (
        missing
        & backup_home.between(0, 1)
        & backup_away.between(0, 1)
        & np.isclose(backup_home + backup_away, 1.0)
    )

    predictions.loc[restored, "market_home_prob"] = backup_home[restored]
    predictions.loc[restored, "market_away_prob"] = backup_away[restored]

    predictions["moneyline_edge"] = (
        predictions["prob_home_win"]
        - predictions["market_home_prob"]
    )

    print("Moneyline backups used:", restored.sum())

    predictions = generate_spread_predictions(
        predictions, models
    )

    predictions = generate_total_predictions(
        predictions, models
    )

    # 9. Validate and export
    output = export_predictions(
        predictions,
        filename='nfl_upcoming_predictions.csv'
    )

    print("=" * 60)
    print("AUTOMATIC REFRESH SUCCESSFUL")
    print("Games predicted:", len(output))
    print("=" * 60)

    return output


if __name__ == "__main__":
    main()
