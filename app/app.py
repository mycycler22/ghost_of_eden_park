import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# app.py, match_sim.py and sim_bundle.joblib all live in this folder
SIM_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SIM_DIR))
from match_sim import simulate_match, default_features

BUNDLE_PATH = SIM_DIR / 'sim_bundle.joblib'

st.set_page_config(page_title='Test Rugby Match Simulator', layout='wide')


@st.cache_resource
def load_bundle(path=BUNDLE_PATH):
    return joblib.load(path)


b = load_bundle()
home_options = list(b['home_enc'].classes_)
venue_options = list(b['venue_enc'].classes_)

st.title('Test Rugby Match Simulator')
st.caption('Pick a matchup and a venue. The model returns the win probability and how much the '
           'venue and home-team effects contribute to it.')

c1, c2, c3 = st.columns(3)
home = c1.selectbox('Home team', home_options)
away = c2.selectbox('Away team', sorted(t for t in b['elo'] if t != home))
home_venues = b.get('home_venues', {}).get(home, venue_options)
venue = c3.selectbox('Venue', home_venues if home_venues else venue_options)

defaults = default_features(b, home, away)
overrides = {}
with st.expander('Match-stat differentials (defaults come from each team\'s average; edit to override)'):
    cols = st.columns(3)
    for i, (name, val) in enumerate(defaults.items()):
        overrides[name] = cols[i % 3].number_input(
            name, value=float(val), step=0.01, format='%.2f', key=f'{name}|{home}|{away}')

r = simulate_match(b, home, away, venue, overrides)

st.subheader(f'{home} vs {away} at {venue}')
m1, m2, m3, m4 = st.columns(4)
m1.metric(f'{home} win probability', f"{r['home_win_prob']:.1%}")
m2.metric('Venue effect (log-odds)', f"{r['venue_effect_logodds']:+.3f}",
          help='The venue term of the model for this match. 0 = an average venue.')
m3.metric('Venue swing', f"{r['venue_swing_pp']:+.2f} pts",
          help='Change in the home win probability caused by the venue, versus an average venue.')
m4.metric('Home-team effect (log-odds)', f"{r['home_team_effect_logodds']:+.3f}",
          delta=f"{r['home_team_swing_pp']:+.2f} pts", delta_color='off')

lo, hi = r['venue_ci']
st.write(f"**Venue effect:** {r['venue_effect_logodds']:+.3f} log-odds "
         f"(95% interval {lo:+.3f} to {hi:+.3f}), ranked {r['venue_rank']} of {r['n_venues']} venues, "
         f"based on {r['venue_matches_in_training']} training matches.")
if r['venue_matches_in_training'] < 3:
    st.warning('Fewer than 3 training matches at this venue. Its effect is shrunk heavily toward the '
               'average, so read it as little more than "no evidence of an effect".')

st.write('**Inputs used**')
st.dataframe(pd.DataFrame({'differential': list(overrides), 'value': [round(v, 3) for v in overrides.values()]}),
             hide_index=True)

with st.expander('How to read this'):
    st.markdown(
        '- The venue and home-team effects are penalized (shrunken) coefficients from a GAM, on the log-odds scale.\n'
        '- The "swing" converts an effect to percentage points for this exact matchup, so the same venue shows a '
        'different swing for a lopsided game than for an even one.\n'
        '- The interval is conditional on the smoothing penalty and ignores shrinkage bias, so it understates the '
        'true uncertainty.')