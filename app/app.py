import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from scipy.special import expit, logit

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

c1, c2, c3 = st.columns(3)
home = c1.selectbox('Home team', home_options)
away = c2.selectbox('Away team', sorted(t for t in b['elo'] if t != home))
home_venues = b.get('home_venues', {}).get(home, venue_options)
venue = c3.selectbox('Venue', home_venues if home_venues else venue_options)

defaults = default_features(b, home, away)


st.subheader('Match-stat Differentials')
st.caption("Home stat - away stat. Default values comes from team averages")
with st.form(key=f'diffs|{home}|{away}'):
    cols=st.columns(3)
    overrides = {}
    for i, (name, val) in enumerate(defaults.items()):
        overrides[name] = cols[i % 3].number_input(
            name, value=float(round(val, 3)), step=0.01, format='%.2f', key=f'{name}|{home}|{away}')
    st.form_submit_button('Run Simulation', type='primary')


r = simulate_match(b, home, away, venue, overrides)

st.subheader(f'{home} vs {away} at {venue}')
m1, m2, m3 = st.columns(3)
p = r['home_win_prob']
eta_avg = logit(p) - r['venue_effect_logodds']        # log-odds of this match at an average venue
p_avg = expit(eta_avg)
lo, hi = r['venue_ci']
swing_lo, swing_hi = 100 * (expit(eta_avg + lo) - p_avg), 100 * (expit(eta_avg + hi) - p_avg)

m1, m2, m3 = st.columns(3)
m1.metric(f'{home} win probability', f"{p:.1%}")
m2.metric('At an average venue', f"{p_avg:.1%}",
          help='The same matchup played at a venue with an average effect.')
m3.metric('Venue swing', f"{r['venue_swing_pp']:+.2f} pts",
          help='Change in the home win probability caused by this venue, versus an average venue.')

st.write(f"**Venue swing:** {r['venue_swing_pp']:+.2f} percentage points "
         f"(95% interval {swing_lo:+.2f} to {swing_hi:+.2f}), ranked {r['venue_rank']} of {r['n_venues']} venues, "
         f"based on {r['venue_matches_in_training']} training matches.")

if r['venue_matches_in_training'] < 3:
    st.warning('Fewer than 3 training matches at this venue. Its effect is shrunk heavily toward the '
               'average, so read it as little more than "no evidence of an effect".')

st.write('**Inputs used**')
st.dataframe(pd.DataFrame({'differential': list(overrides), 'value': [round(v, 3) for v in overrides.values()]}),
             hide_index=True)