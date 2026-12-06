import numpy as np
import pandas as pd
from scipy.special import expit, logit



def build_team_profiles(df, model_features, home_col='home_team', away_col='away_team'):
    """Each team's average differential from its own point of view, using the *_diff columns
    (the condensed model set has no raw home_/away_ stats). Home rows count +diff, away rows -diff."""
    feats = [f for f in model_features if f != 'elo_diff' and f in df.columns]
    rows = []
    for f in feats:
        v = pd.to_numeric(df[f], errors='coerce')
        rows.append(pd.DataFrame({'team': df[home_col], 'feature': f, 'v': v}))
        rows.append(pd.DataFrame({'team': df[away_col], 'feature': f, 'v': -v}))
    long = pd.concat(rows)
    return long.groupby(['team', 'feature'])['v'].mean().unstack('feature')


def default_features(bundle, home, away):
    """Matchup differentials: Elo gap from final ratings; every other feature is
    (home team's average differential) - (away team's average differential)."""
    feats = {}
    prof = bundle['profiles']
    for name in bundle['model_features']:
        if name == 'elo_diff':
            feats[name] = float(bundle['elo'].get(home, 1000) - bundle['elo'].get(away, 1000))
            continue
        v = np.nan
        if name in prof.columns and home in prof.index and away in prof.index:
            v = prof.loc[home, name] - prof.loc[away, name]
        feats[name] = 0.0 if pd.isna(v) else float(v)
    return feats

def simulate_match(bundle, home, away, venue, overrides=None, width=0.95):
    gam, mf = bundle['gam'], bundle['model_features']
    V, H = bundle['V'], bundle['H']
    z = 1e-9

    feats = default_features(bundle, home, away)
    if overrides:
        feats.update({k: float(v) for k, v in overrides.items()})

    x = np.zeros((1, len(mf) + 2))
    x[0, :len(mf)] = [feats[m] for m in mf]
    x[0, V] = bundle['venue_enc'].transform([venue])[0]
    x[0, H] = bundle['home_enc'].transform([home])[0]

    p = float(np.clip(gam.predict_proba(x)[0], z, 1 - z))
    eta = float(logit(p))

    v_eff, v_ci = gam.partial_dependence(term=V, X=x, width=width)
    h_eff = float(gam.partial_dependence(term=H, X=x)[0])
    v_eff = float(v_eff[0]) if np.ndim(v_eff) else float(v_eff)
    v_lo, v_hi = [float(c) for c in np.ravel(v_ci)]

    # rank of this venue's effect among all venues (1 = largest)
    n_v = len(bundle['venue_enc'].classes_)
    grid = np.tile(x, (n_v, 1)); grid[:, V] = np.arange(n_v)
    all_v = gam.partial_dependence(term=V, X=grid)
    rank = int((all_v > v_eff).sum() + 1)

    return {
        'home': home, 'away': away, 'venue': venue,
        'home_win_prob': p, 'away_win_prob': 1 - p,
        'venue_effect_logodds': v_eff, 'venue_ci': (v_lo, v_hi),
        'venue_swing_pp': float(100 * (p - expit(eta - v_eff))),     # vs a venue with effect 0 (average venue)
        'venue_rank': rank, 'n_venues': n_v,
        'venue_matches_in_training': int(bundle['venue_counts'].get(venue, 0)),
        'home_team_effect_logodds': h_eff,
        'home_team_swing_pp': float(100 * (p - expit(eta - h_eff))),
        'features': feats,
    }