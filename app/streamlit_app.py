"""PUBG cheater detection: prediction GUI (bonus B2).

Run from the repository root:
    streamlit run app/streamlit_app.py
"""
import json
import math
import sys
from pathlib import Path

import __main__
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit import runtime

if __name__ == "__main__" and not runtime.exists():
    raise SystemExit("Launch this app with: python -m streamlit run app/streamlit_app.py")

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "app"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from inputs import EXAMPLES, FIELDS, defaults, validate  # noqa: E402
from src.features.build import build_features  # noqa: E402

# Pipelines saved from a notebook refer to "__main__.build_features"; make that name available here.
__main__.build_features = build_features

MODELS_DIR = ROOT / "models"
TRAIN_DATA = ROOT / "data" / "processed" / "train_labeled.csv"
FINAL_MODEL = "final_model.joblib"  # tuned model saved by `python -m src.models.tune` (Khalifa)

# Engineered values that can explain a result: column -> label
EXPLAINED = {
    "headshot_share": "Headshot share",
    "kills_per_minute": "Kills per minute",
    "damage_per_minute": "Damage per minute",
    "walk_m_per_second": "Walking speed",
    "longestKill": "Longest kill",
}

PALETTE = {
    "ink": "#121C24",      # page
    "surface": "#1A2731",  # panels
    "line": "#2A3B48",     # borders, grid
    "ivory": "#EEE7D8",    # text
    "mist": "#8EA2B1",     # secondary text
    "zone": "#3F7FDB",     # blue zone
    "safe": "#F6F2E8",     # safe zone circle
    "flare": "#FF6A3D",    # flagged
    "amber": "#E9B44C",    # close to the line
}

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700&family=Barlow:wght@400;500;600&display=swap');

html, body, p, label, input, textarea, button, .stMarkdown {{
    font-family: 'Barlow', system-ui, sans-serif;
}}
[data-testid="stIconMaterial"] {{ font-family: 'Material Symbols Rounded' !important; }}
h1, .verdict-title, .risk-number {{ font-family: 'Barlow Condensed', 'Arial Narrow', sans-serif !important; }}

[data-testid="stAppViewContainer"] {{
    background:
        radial-gradient(ellipse 70% 55% at 50% 0%, rgba(63, 127, 219, 0.16), transparent 70%),
        linear-gradient({PALETTE['line']}33 1px, transparent 1px) 0 0 / 56px 56px,
        linear-gradient(90deg, {PALETTE['line']}33 1px, transparent 1px) 0 0 / 56px 56px,
        {PALETTE['ink']};
}}
[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ max-width: 940px; padding-top: 3.2rem; }}

h1 {{ font-size: 3.6rem !important; font-weight: 700 !important; line-height: 0.95 !important;
      letter-spacing: -0.005em; color: {PALETTE['ivory']} !important; padding-bottom: 0.3rem !important; }}
.lede {{ color: {PALETTE['mist']}; font-size: 1.08rem; margin: 0 0 1.8rem; }}

.stButton button {{
    border-radius: 3px; background: {PALETTE['surface']}; border: 1px solid {PALETTE['line']};
    color: {PALETTE['ivory']}; font-family: 'Barlow Condensed', sans-serif; font-size: 1.12rem;
    font-weight: 600; padding: 0.5rem 0; transition: border-color .15s, background .15s;
}}
.stButton button:hover {{ border-color: {PALETTE['zone']}; background: #1F3040; color: {PALETTE['safe']}; }}
[data-testid="stFormSubmitButton"] button {{ border-radius: 3px; background: {PALETTE['zone']}; border: none;
    color: #fff; font-family: 'Barlow Condensed', sans-serif; font-size: 1.08rem; font-weight: 600;
    padding: 0.4rem 1.8rem; }}
[data-testid="stFormSubmitButton"] button:hover {{ background: #5390E6; }}
button:focus-visible {{ outline: 2px solid {PALETTE['safe']} !important; outline-offset: 2px; }}

[data-testid="stExpander"] details {{ border: 1px solid {PALETTE['line']}; border-radius: 3px;
                                      background: rgba(26, 39, 49, 0.7); }}
[data-testid="stForm"] {{ border: none; padding: 0; }}
[data-testid="stNumberInputContainer"] {{ border-radius: 3px; }}

.result {{ display: grid; grid-template-columns: minmax(0, 310px) 1fr; gap: 2.4rem; align-items: center;
           margin: 1.6rem 0 1.6rem; padding: 1.4rem; border: 1px solid {PALETTE['line']}; border-radius: 4px;
           background: linear-gradient(160deg, rgba(26, 39, 49, 0.92), rgba(18, 28, 36, 0.92)); }}
.zone svg {{ width: 100%; display: block; border-radius: 2px; }}
.zone p {{ color: {PALETTE['mist']}; font-size: 0.85rem; margin: 0.55rem 0 0; }}
.marker {{ animation: drop 0.8s cubic-bezier(.2,.8,.2,1) both; }}
@keyframes drop {{ from {{ transform: translate(var(--dx), var(--dy)); opacity: 0.2; }}
                   to {{ transform: translate(0, 0); opacity: 1; }} }}
.pulse {{ transform-box: fill-box; transform-origin: center; animation: pulse 1.6s ease-out 0.8s 2; opacity: 0; }}
@keyframes pulse {{ from {{ transform: scale(0.6); opacity: 0.7; }} to {{ transform: scale(2.4); opacity: 0; }} }}
@media (prefers-reduced-motion: reduce) {{ .marker, .pulse {{ animation: none; }} }}

.risk-number {{ font-size: 5.6rem; font-weight: 700; line-height: 0.85; }}
.verdict-title {{ font-size: 1.85rem; font-weight: 600; margin: 0.55rem 0 1rem; }}
.reasons {{ list-style: none; padding: 0 !important; margin: 0 !important; }}
.reasons li {{ margin: 0 !important; color: {PALETTE['mist']}; padding: 0.45rem 0;
               border-top: 1px solid {PALETTE['line']}; }}
.reasons strong {{ color: {PALETTE['ivory']}; font-weight: 600; }}
.hint {{ color: {PALETTE['mist']}; font-size: 1.08rem; }}
@media (max-width: 640px) {{ h1 {{ font-size: 2.5rem !important; }}
    .result {{ grid-template-columns: 1fr; gap: 1.3rem; padding: 1rem; }} .risk-number {{ font-size: 4.2rem; }} }}
</style>
"""


@st.cache_resource
def load_model(filename):
    return joblib.load(MODELS_DIR / filename)


@st.cache_data
def load_catalog():
    """file -> {name, f1, roc_auc, threshold} from the tuning metadata and the baseline metadata."""
    catalog = {}
    baseline = MODELS_DIR / "metadata.json"  # notebook 03 (untuned baselines)
    if baseline.exists():
        for name, info in json.loads(baseline.read_text()).get("models", {}).items():
            catalog[info["file"]] = {"name": f"{name} (baseline)", "f1": info.get("f1"),
                                     "roc_auc": info.get("roc_auc"), "threshold": 0.5}
    tuned = MODELS_DIR / "final_metadata.json"  # src/models/tune.py (tuned models + chosen thresholds)
    if tuned.exists():
        for info in json.loads(tuned.read_text()).get("models", {}).values():
            cv = info.get("cv", {})
            catalog[info["file"]] = {"name": f"{info['name']} (tuned)", "f1": cv.get("f1"),
                                     "roc_auc": cv.get("roc_auc"), "threshold": info.get("threshold", 0.5)}
    return catalog


@st.cache_data
def clean_reference():
    """Engineered values of clean (label 0) training players, used to explain a result."""
    if not TRAIN_DATA.exists():
        return None
    rows = pd.read_csv(TRAIN_DATA)
    return build_features(rows[rows["is_cheater"] == 0])[list(EXPLAINED)]


def zone_svg(risk, threshold, flagged):
    """PUBG-style play zone: the white circle is the threshold; the farther out the marker, the higher the risk."""
    size, centre, edge = 320, 160, 146
    safe_r = threshold * edge
    angle = math.radians(-38)
    distance = min(risk or 0.0, 1.0) * edge
    x, y = centre + distance * math.cos(angle), centre + distance * math.sin(angle)
    colour = PALETTE["flare"] if flagged else PALETTE["safe"]
    grid = "".join(
        f'<line x1="{i}" y1="0" x2="{i}" y2="{size}"/><line x1="0" y1="{i}" x2="{size}" y2="{i}"/>'
        for i in range(40, size, 40)
    )
    marker = "" if risk is None else f"""
  <g class="marker" style="--dx:{centre - x:.1f}px; --dy:{centre - y:.1f}px">
    <circle class="pulse" cx="{x:.1f}" cy="{y:.1f}" r="10" fill="none" stroke="{colour}" stroke-width="2"/>
    <circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="{colour}" opacity="0.22"/>
    <circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="{colour}" stroke="{PALETTE['ink']}" stroke-width="2"/>
  </g>"""
    label = "No player checked yet" if risk is None else f"Cheating risk {risk:.0%}, threshold {threshold:.0%}"
    return f"""<div class="zone">
<svg viewBox="0 0 {size} {size}" role="img" aria-label="{label}">
  <defs>
    <radialGradient id="blue" cx="50%" cy="50%" r="70%">
      <stop offset="0%" stop-color="{PALETTE['zone']}" stop-opacity="0.18"/>
      <stop offset="100%" stop-color="{PALETTE['zone']}" stop-opacity="0.5"/>
    </radialGradient>
    <radialGradient id="land" cx="45%" cy="40%" r="75%">
      <stop offset="0%" stop-color="#243644"/>
      <stop offset="100%" stop-color="{PALETTE['ink']}"/>
    </radialGradient>
  </defs>
  <rect width="{size}" height="{size}" fill="{PALETTE['ink']}"/>
  <rect width="{size}" height="{size}" fill="url(#blue)"/>
  <g stroke="{PALETTE['line']}" stroke-width="1">{grid}</g>
  <circle cx="{centre}" cy="{centre}" r="{safe_r:.1f}" fill="url(#land)"/>
  <circle cx="{centre}" cy="{centre}" r="{safe_r:.1f}" fill="none" stroke="{PALETTE['safe']}" stroke-width="2.5"/>
  <circle cx="{centre}" cy="{centre}" r="{edge}" fill="none" stroke="{PALETTE['zone']}" stroke-width="1.5"
          stroke-dasharray="4 6"/>{marker}
</svg>
<p>Outside the white circle means flagged.</p>
</div>"""


def verdict(risk, threshold):
    if risk >= threshold:
        return "Flagged for review", PALETTE["flare"]
    if risk >= 0.6 * threshold:
        return "Close to the line", PALETTE["amber"]
    return "No flag", PALETTE["ivory"]


def top_reasons(row, limit=3):
    """The engineered values that are most unusual compared with clean training players."""
    reference = clean_reference()
    if reference is None:
        return []
    engineered = build_features(row).iloc[0]
    ranked = []
    for column, label in EXPLAINED.items():
        value = engineered[column]
        if pd.notna(value):
            ranked.append((float(np.mean(reference[column].dropna().to_numpy() < value)), label))
    ranked.sort(reverse=True)
    return [(label, share) for share, label in ranked[:limit] if share >= 0.75]


def load_example(name):
    for field, value in EXAMPLES[name].items():
        st.session_state[field] = value
    st.session_state["checked"] = dict(EXAMPLES[name])
    st.session_state["active_example"] = name


# ---------------------------------------------------------------- page
st.set_page_config(page_title="PUBG Cheater Detection", page_icon="🎯", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)

for field, value in defaults().items():
    st.session_state.setdefault(field, value)

available = sorted(p.name for p in MODELS_DIR.glob("*.joblib"))
if not available:
    st.title("PUBG cheater detection")
    st.error(
        "No saved models found in models/. Run notebooks/03_model_comparison.ipynb "
        "or run `python -m src.models.tune` from the repository root to export a model, "
        "then reload this page."
    )
    st.stop()

catalog = load_catalog()
if FINAL_MODEL in available:
    default_file = FINAL_MODEL
else:  # before tuning: start with the model that has the best cross-validation F1
    scored = [f for f in available if catalog.get(f, {}).get("f1") is not None]
    default_file = max(scored, key=lambda f: catalog[f]["f1"]) if scored else available[0]

with st.sidebar:
    model_file = st.selectbox("Model", available, index=available.index(default_file),
                              format_func=lambda f: catalog.get(f, {}).get("name", f.removesuffix(".joblib")))
    info = catalog.get(model_file, {})
    tuned_threshold = float(info.get("threshold", 0.5))
    threshold = st.slider("Flag players above this risk", 0.05, 0.95, round(tuned_threshold, 2), 0.01,
                          key=f"threshold_{model_file}",
                          help=f"Starts at the threshold chosen for this model ({tuned_threshold:.2f}).")
    if info.get("f1") is not None:
        st.caption(f"Cross-validation: F1 {info['f1']:.2f}, ROC-AUC {info['roc_auc']:.2f}")

st.title("PUBG cheater detection")
st.markdown('<p class="lede">Pick a player or enter match stats to get a cheating risk.</p>',
            unsafe_allow_html=True)

active = st.session_state.get("active_example")
if active:
    st.markdown(f"""<style>.st-key-example_{active.replace(' ', '_')} button {{
        border-color: {PALETTE['zone']}; background: #1F3346; box-shadow: inset 0 -2px 0 {PALETTE['zone']}; }}
        </style>""", unsafe_allow_html=True)

for column, name in zip(st.columns(len(EXAMPLES)), EXAMPLES):
    column.button(name, on_click=load_example, args=(name,), use_container_width=True, key=f"example_{name.replace(' ', '_')}")

result = st.container()

with st.expander("Enter stats yourself", expanded=False):
    with st.form("player"):
        for start in range(0, len(FIELDS), 3):
            for column, name in zip(st.columns(3), list(FIELDS)[start:start + 3]):
                label, low, high, step, *_ = FIELDS[name]
                column.number_input(label, min_value=low, max_value=high, step=step, key=name)
        submitted = st.form_submit_button("Check player")
    if submitted:
        values = {name: st.session_state[name] for name in FIELDS}
        errors = validate(values)
        if errors:
            st.session_state.pop("checked", None)
            for message in errors:
                st.error(message)
        else:
            st.session_state["checked"] = values
            st.session_state.pop("active_example", None)

with result:
    if "checked" not in st.session_state:
        st.markdown(
            f'<div class="result">{zone_svg(None, threshold, False)}'
            '<p class="hint">Choose a player above to see where they land.</p></div>',
            unsafe_allow_html=True,
        )
    else:
        row = pd.DataFrame([st.session_state["checked"]])[list(FIELDS)]
        risk = float(load_model(model_file).predict_proba(row)[0, 1])
        title, colour = verdict(risk, threshold)
        reasons = "".join(
            f"<li><strong>{label}</strong> is higher than {share:.0%} of clean players</li>"
            for label, share in top_reasons(row)
        ) or "<li>Nothing in these stats stands out from clean players.</li>"
        st.markdown(
            f'<div class="result">{zone_svg(risk, threshold, risk >= threshold)}<div>'
            f'<div class="risk-number" style="color:{colour}">{risk:.0%}</div>'
            f'<div class="verdict-title" style="color:{colour}">{title}</div>'
            f'<ul class="reasons">{reasons}</ul></div></div>',
            unsafe_allow_html=True,
        )
