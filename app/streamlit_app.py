import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from src.explain import (build_lime_explainer, build_shap_explainer,
                         lime_explain, shap_explain, agreement)

st.set_page_config(page_title="Credit Default Risk Explainer", layout="wide")

# =====================================================================
# Styling
# =====================================================================
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@500;600&display=swap');
html, body, [class*="css"], .stMarkdown, button, input, select, textarea { font-family: 'Inter', sans-serif; }

.stApp { background: linear-gradient(135deg, #dfe6ff 0%, #f3e3ff 30%, #d8f3ff 65%, #fff0d6 100%); background-attachment: fixed; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 4.2rem; padding-left: 3rem; padding-right: 3rem; max-width: 1600px; }
#MainMenu, footer { visibility: hidden; }
[data-testid="InputInstructions"] { display: none; }

@keyframes gradientShift { 0% {background-position: 0% 50%;} 50% {background-position: 100% 50%;} 100% {background-position: 0% 50%;} }
@keyframes fadeUp { from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: none;} }
@keyframes slideIn { from {left: 0%;} to {left: var(--pos);} }
@keyframes pulseGlow { 0%,100% {box-shadow: 0 0 0 0 rgba(255,255,255,.55);} 50% {box-shadow: 0 0 0 10px rgba(255,255,255,0);} }
@keyframes floatCard { 0%,100% {transform: translateY(0) rotate(-4deg);} 50% {transform: translateY(-10px) rotate(-3deg);} }
@keyframes shine { 0% {background-position: 160% 0;} 60%,100% {background-position: -60% 0;} }

/* ---------------- hero with credit card ---------------- */
.hero { background: linear-gradient(120deg, #6366f1, #8b5cf6, #ec4899, #f59e0b); background-size: 300% 300%;
  animation: gradientShift 14s ease infinite, fadeUp .7s ease both; border-radius: 26px; padding: 2.4rem 2.8rem;
  color: white; box-shadow: 0 22px 44px rgba(99,102,241,.28); margin-bottom: 1.4rem;
  display: flex; align-items: center; justify-content: space-between; gap: 2rem; flex-wrap: wrap; }
.hero-text { flex: 1 1 420px; min-width: 280px; }
.hero h1 { color: white; font-size: 2.5rem; font-weight: 800; margin: 0 0 .5rem 0; padding: 0; letter-spacing: -.02em; line-height: 1.15; }
.hero p { color: rgba(255,255,255,.94); font-size: 1.08rem; margin: 0; max-width: 780px; line-height: 1.55; }
.hero .pill { display: inline-block; background: rgba(255,255,255,.2); border: 1px solid rgba(255,255,255,.4);
  padding: .3rem .9rem; border-radius: 999px; font-size: .8rem; font-weight: 600; margin: 1rem .45rem 0 0; }

.cc-wrap { position: relative; width: 350px; height: 225px; flex: 0 0 350px; margin-right: 1rem; }
.cc { position: absolute; top: 0; left: 0; box-sizing: border-box; width: 330px; height: 202px; border-radius: 20px; padding: 1.15rem 1.4rem;
  background: linear-gradient(135deg, #1e1b4b 0%, #3730a3 45%, #6d28d9 75%, #be185d 100%); color: white; overflow: hidden;
  box-shadow: 0 24px 40px rgba(30,27,75,.45); animation: floatCard 6s ease-in-out infinite; z-index: 2; }
.cc::after { content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none;
  background: linear-gradient(115deg, transparent 30%, rgba(255,255,255,.25) 50%, transparent 70%); background-size: 250% 100%;
  animation: shine 5s ease-in-out infinite; }
.cc.back { top: 22px; left: 20px; z-index: 1; opacity: .55; animation: none; transform: rotate(5deg);
  background: linear-gradient(135deg, #0f172a, #334155); box-shadow: 0 18px 30px rgba(15,23,42,.3); }
.cc.back::after { display: none; }
.cc-top { display: flex; align-items: center; }
.cc-chip { width: 46px; height: 35px; border-radius: 7px; position: relative; box-sizing: border-box;
  background: linear-gradient(135deg, #fde68a, #f59e0b 55%, #fcd34d); box-shadow: inset 0 0 0 1px rgba(0,0,0,.18); }
.cc-chip::before { content: ""; position: absolute; left: 0; right: 0; top: 50%; height: 1px; background: rgba(120,70,0,.5); }
.cc-chip::after { content: ""; position: absolute; top: 0; bottom: 0; left: 50%; width: 1px; background: rgba(120,70,0,.5); }
.cc-nfc { position: relative; width: 26px; height: 26px; margin-left: .9rem; }
.cc-nfc span { position: absolute; top: 50%; left: 0; box-sizing: border-box; border: 2px solid transparent;
  border-right-color: rgba(255,255,255,.85); border-radius: 50%; transform: translateY(-50%); }
.cc-nfc span:nth-child(1) { width: 8px; height: 8px; }
.cc-nfc span:nth-child(2) { width: 16px; height: 16px; }
.cc-nfc span:nth-child(3) { width: 24px; height: 24px; }
.cc-brand { margin-left: auto; font-size: .68rem; font-weight: 700; letter-spacing: .16em; opacity: .92; text-align: right; }
.cc-number { display: flex; justify-content: space-between; font-family: 'JetBrains Mono', monospace; font-size: 1.15rem; font-weight: 600; letter-spacing: .08em; margin: 1.7rem 0 1.1rem 0; }
.cc-bottom { display: flex; justify-content: space-between; }
.cc-lbl { font-size: .56rem; letter-spacing: .14em; opacity: .75; font-weight: 600; }
.cc-val { font-size: .8rem; font-weight: 700; letter-spacing: .08em; margin-top: .15rem; }

/* ---------------- headings, cards, chips ---------------- */
.section-title { font-size: 1.3rem; font-weight: 800; color: #1e293b; margin: 1.6rem 0 .6rem 0; letter-spacing: -.01em; display: flex; align-items: center; }
.section-title::before { content: ""; display: inline-block; width: 26px; height: 19px; border-radius: 5px; margin-right: .7rem; flex: 0 0 26px;
  background: linear-gradient(135deg, #fde68a, #f59e0b 60%, #fcd34d); box-shadow: 0 3px 8px rgba(245,158,11,.35); }
.section-sub { color: #566178; font-size: .93rem; margin: -.3rem 0 .8rem 0; }

.card { background: linear-gradient(145deg, rgba(255,255,255,.55), rgba(238,242,255,.78)); backdrop-filter: blur(6px);
  border: 1px solid rgba(99,102,241,.18); border-radius: 18px; padding: 1.1rem 1.3rem; box-shadow: 0 8px 24px rgba(30,41,59,.08);
  animation: fadeUp .65s ease both; transition: transform .25s ease, box-shadow .25s ease; margin-bottom: .8rem; }
.card:hover { transform: translateY(-4px); box-shadow: 0 16px 34px rgba(99,102,241,.2); }
.card .label { font-size: .74rem; text-transform: uppercase; letter-spacing: .07em; color: #566178; font-weight: 700; }
.card .value { font-size: 1.85rem; font-weight: 800; color: #1e293b; line-height: 1.25; margin-top: .15rem; }
.card .sub { font-size: .84rem; color: #566178; margin-top: .2rem; line-height: 1.4; }

/* ---------------- risk score shown as a credit card ---------------- */
.cc-result { position: relative; overflow: hidden; border-radius: 24px; padding: 1.5rem 1.9rem 1.6rem 1.9rem; color: white; margin-bottom: 1rem;
  background: var(--grad); box-shadow: 0 20px 40px rgba(30,41,59,.28); animation: fadeUp .7s ease both; }
.cc-result::after { content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none;
  background: linear-gradient(115deg, transparent 30%, rgba(255,255,255,.2) 50%, transparent 70%); background-size: 250% 100%;
  animation: shine 6s ease-in-out infinite; }
.cc-score { font-size: 3.6rem; font-weight: 800; letter-spacing: -.02em; line-height: 1.05; margin: 1.1rem 0 .15rem 0; }
.cc-level { font-size: 1rem; font-weight: 600; opacity: .95; letter-spacing: .02em; margin-bottom: 1.3rem; }
.meter-wrap { padding: .4rem .3rem 0 .3rem; position: relative; z-index: 1; }
.meter-track { height: 14px; border-radius: 999px; position: relative; background: linear-gradient(90deg, #34d399 0%, #fbbf24 50%, #f87171 100%);
  box-shadow: inset 0 0 0 2px rgba(255,255,255,.55); }
.meter-marker { position: absolute; top: -8px; left: var(--pos); width: 30px; height: 30px; border-radius: 50%; background: white;
  border: 5px solid #1e293b; transform: translateX(-50%); animation: slideIn 1.3s cubic-bezier(.2,.8,.2,1) both, pulseGlow 2.4s ease-in-out 1.3s infinite; }
.meter-scale { display: flex; justify-content: space-between; font-size: .78rem; color: rgba(255,255,255,.88); margin-top: .6rem; font-weight: 600; }

.chip { display: inline-block; padding: .28rem .75rem; border-radius: 999px; font-size: .82rem; font-weight: 600; margin: .15rem .25rem .15rem 0; background: #e0e7ff; color: #4338ca; }
.chip.shared { background: #bbf7d0; color: #15803d; }
.chip.up { background: #fecdd3; color: #be123c; }
.chip.down { background: #c7d2fe; color: #3730a3; }
.badge { display: inline-block; padding: .2rem .65rem; border-radius: 999px; font-size: .78rem; font-weight: 700; }
.badge.good { background: #bbf7d0; color: #15803d; }
.badge.mid { background: #fde68a; color: #b45309; }
.badge.low { background: #fecdd3; color: #be123c; }

.note { background: linear-gradient(120deg, rgba(224,231,255,.9), rgba(250,232,255,.9)); border-left: 5px solid #8b5cf6; border-radius: 14px;
  padding: 1rem 1.2rem; color: #334155; font-size: .93rem; line-height: 1.6; animation: fadeUp .7s ease both; }
.story { background: linear-gradient(145deg, rgba(255,255,255,.55), rgba(238,242,255,.8)); border-radius: 18px; padding: 1.3rem 1.5rem;
  border: 1px solid rgba(99,102,241,.18); box-shadow: 0 8px 24px rgba(30,41,59,.08); font-size: 1.03rem; line-height: 1.7; color: #1e293b; animation: fadeUp .7s ease both; }

/* ---------------- form: dark stripe like the back of a card ---------------- */
[data-testid="stForm"] { background: linear-gradient(135deg, rgba(224,231,255,.85), rgba(245,232,255,.8), rgba(207,243,255,.75));
  border: 1px solid rgba(99,102,241,.2); border-top: 18px solid #312e81; border-radius: 22px; padding: 1.4rem 1.6rem; box-shadow: 0 10px 30px rgba(30,41,59,.08); }
[data-testid="stForm"] input, [data-testid="stForm"] [data-baseweb="select"] > div { background: rgba(255,255,255,.85); }

[data-testid="stFormSubmitButton"] button, .stButton button { background: linear-gradient(120deg, #6366f1, #8b5cf6, #ec4899); background-size: 200% 200%;
  color: white; border: none; border-radius: 14px; padding: .65rem 1.4rem; font-weight: 700; letter-spacing: .01em;
  box-shadow: 0 10px 22px rgba(99,102,241,.3); transition: transform .2s ease, box-shadow .2s ease, background-position .6s ease; }
[data-testid="stFormSubmitButton"] button:hover, .stButton button:hover { transform: translateY(-2px) scale(1.01); background-position: 100% 0;
  box-shadow: 0 16px 28px rgba(139,92,246,.38); color: white; border: none; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { border-radius: 12px; padding: .55rem 1.3rem; background: rgba(255,255,255,.55); font-weight: 600; border: 1px solid rgba(99,102,241,.18); }
.stTabs [aria-selected="true"] { background: linear-gradient(120deg, #6366f1, #8b5cf6); color: white !important; border: none; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stSidebar"] { background: linear-gradient(180deg, #dfe6ff, #f6e3ff); }
/* ---------------- plain language shown as a bank statement ---------------- */
@keyframes rowIn { from {opacity: 0; transform: translateX(-16px);} to {opacity: 1; transform: none;} }
@keyframes coinFlip { 0%,100% {transform: scaleX(1);} 50% {transform: scaleX(.12);} }
@keyframes coinBob { 0%,100% {margin-top: 0;} 50% {margin-top: -7px;} }
@keyframes stampIn { 0% {opacity: 0; transform: rotate(-8deg) scale(2.4);} 60% {opacity: 1; transform: rotate(-8deg) scale(.92);} 100% {opacity: 1; transform: rotate(-8deg) scale(1);} }
@keyframes balancePulse { 0%,100% {box-shadow: 0 0 0 0 rgba(99,102,241,0);} 50% {box-shadow: 0 0 0 8px rgba(99,102,241,.16);} }

.stmt { position: relative; background: #fffdf7; border-radius: 4px 4px 18px 18px; padding: 1.6rem 1.8rem 1.3rem 1.8rem; color: #1e293b;
  box-shadow: 0 18px 40px rgba(30,41,59,.18); animation: fadeUp .7s ease both; margin: .9rem 0 .5rem 0; }
.stmt::before { content: ""; position: absolute; left: 0; right: 0; top: -8px; height: 8px;
  background: radial-gradient(circle at 8px 0, transparent 6px, #fffdf7 6.5px); background-size: 16px 8px; background-repeat: repeat-x; }
.stmt-head { display: flex; justify-content: space-between; align-items: center; gap: 1rem; padding-bottom: .9rem; border-bottom: 2px solid #1e293b; }
.stmt-title { font-family: 'JetBrains Mono', ui-monospace, monospace; font-weight: 700; font-size: 1.2rem; letter-spacing: .14em; }
.stmt-sub { font-size: .76rem; color: #64748b; margin-top: .25rem; line-height: 1.45; }
.coins { display: flex; gap: .35rem; align-items: flex-end; }
.coin { display: block; width: 28px; height: 28px; border-radius: 50%; position: relative;
  background: radial-gradient(circle at 35% 30%, #fff3b0, #f59e0b 60%, #b45309); box-shadow: inset 0 0 0 3px rgba(180,83,9,.45), 0 4px 8px rgba(180,83,9,.3);
  animation: coinFlip 2.6s ease-in-out infinite, coinBob 2.6s ease-in-out infinite; }
.coin::after { content: "\\24"; position: absolute; inset: 0; display: flex; align-items: center; justify-content: center;
  font-family: 'JetBrains Mono', monospace; font-weight: 700; font-size: .85rem; color: rgba(120,53,15,.85); }
.coin:nth-child(2) { animation-delay: .35s; }
.coin:nth-child(3) { animation-delay: .7s; }
.stmt-summary { display: flex; gap: .9rem; margin: 1rem 0 .8rem 0; flex-wrap: wrap; }
.stmt-box { flex: 1 1 180px; border: 1.5px dashed #cbd5e1; border-radius: 10px; padding: .6rem .9rem; }
.stmt-box .l { font-size: .68rem; letter-spacing: .09em; text-transform: uppercase; color: #64748b; font-weight: 700; }
.stmt-box .v { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: 1.55rem; font-weight: 700; margin-top: .1rem; }
.st-grid { display: grid; grid-template-columns: minmax(0, 1fr) 84px 84px; gap: .6rem; align-items: center; }
.st-head { padding: .4rem 0; font-size: .68rem; letter-spacing: .09em; text-transform: uppercase; color: #64748b; font-weight: 700; border-bottom: 1px solid #1e293b; }
.st-head div:nth-child(2), .st-head div:nth-child(3) { text-align: right; }
.st-row { padding: .55rem 0; border-bottom: 1px dashed #dbe2ea; opacity: 0; animation: rowIn .5s ease forwards; }
.st-desc { font-size: .88rem; font-weight: 500; line-height: 1.35; }
.st-tag { display: inline-block; margin-left: .5rem; font-size: .58rem; padding: .08rem .4rem; border-radius: 4px; letter-spacing: .07em; font-weight: 700; vertical-align: 1px; }
.st-amt, .st-bal { font-family: 'JetBrains Mono', ui-monospace, monospace; font-size: .9rem; text-align: right; }
.st-bal { color: #475569; }
.st-row.debit .st-amt { color: #be123c; font-weight: 700; }
.st-row.debit .st-tag { background: #ffe4e6; color: #be123c; }
.st-row.credit .st-amt { color: #15803d; font-weight: 700; }
.st-row.credit .st-tag { background: #dcfce7; color: #15803d; }
.st-row.total { border-top: 2px solid #1e293b; border-bottom: none; background: #f1f5f9; border-radius: 0 0 8px 8px; padding: .75rem .4rem; }
.st-row.total .st-desc { font-weight: 800; text-transform: uppercase; letter-spacing: .06em; font-size: .82rem; }
.st-row.total .st-bal { color: #1e293b; font-weight: 800; font-size: 1.15rem; }
.stmt-foot { display: flex; justify-content: space-between; align-items: center; gap: 1rem; margin-top: 1.1rem; font-size: .72rem; color: #64748b; line-height: 1.5; }
.stamp { flex: 0 0 auto; border: 3px double var(--c); color: var(--c); border-radius: 8px; padding: .3rem .9rem; font-weight: 800; letter-spacing: .14em;
  font-size: .95rem; opacity: 0; animation: stampIn .5s cubic-bezier(.2,.8,.2,1) forwards; text-transform: uppercase; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# =====================================================================
# Artifacts (loaded once, never retrained)
# =====================================================================
@st.cache_resource
def load_artifacts():
    model = joblib.load(ROOT / "models" / "model.joblib")
    X_train = joblib.load(ROOT / "models" / "lime_train.joblib")
    background = joblib.load(ROOT / "models" / "background.joblib")
    return (model, X_train,
            build_lime_explainer(X_train, seed=42),
            build_shap_explainer(model, background))


model, X_train, lime_exp, shap_exp = load_artifacts()
FEATURES = list(X_train.columns)

# =====================================================================
# Labels and helpers
# =====================================================================
SEX = {1: "Male", 2: "Female"}
EDU = {1: "Graduate school", 2: "University", 3: "High school", 4: "Other"}
MAR = {1: "Married", 2: "Single", 3: "Other"}
MONTHS = ["September", "August", "July", "June", "May", "April"]
SHORT = ["Sep", "Aug", "Jul", "Jun", "May", "Apr"]
PAY_HELP = "-2 = no consumption · -1 = paid in full · 0 = revolving credit · 1 to 8 = months of delay"

PRETTY = {"limit_bal": "Credit limit", "sex": "Sex", "education": "Education",
          "marriage": "Marital status", "age": "Age"}
for i, m in enumerate(SHORT, 1):
    PRETTY[f"pay_{i}"] = f"Repayment status ({m})"
    PRETTY[f"bill_amt{i}"] = f"Bill amount ({m})"
    PRETTY[f"pay_amt{i}"] = f"Payment made ({m})"

LEVEL_GRAD = {
    "Low": "linear-gradient(135deg, #0f766e 0%, #10b981 60%, #34d399 100%)",
    "Moderate": "linear-gradient(135deg, #b45309 0%, #f59e0b 60%, #fbbf24 100%)",
    "High": "linear-gradient(135deg, #7f1d1d 0%, #e11d48 60%, #fb7185 100%)",
}


def show_val(f, v):
    if f == "sex":
        return SEX.get(int(v), str(v))
    if f == "education":
        return EDU.get(int(v), str(v))
    if f == "marriage":
        return MAR.get(int(v), str(v))
    return f"{v:,.0f}"


def label(f, x):
    return f"{PRETTY[f]} = {show_val(f, x[f])}"


def card(lbl, value, sub="", delay=0.0, accent=None):
    style = f"animation-delay:{delay}s;"
    if accent:
        style += f"border-top:4px solid {accent};"
    return (f'<div class="card" style="{style}"><div class="label">{lbl}</div>'
            f'<div class="value">{value}</div><div class="sub">{sub}</div></div>')


def title(text, sub=""):
    st.markdown(f'<div class="section-title">{text}</div>', unsafe_allow_html=True)
    if sub:
        st.markdown(f'<div class="section-sub">{sub}</div>', unsafe_allow_html=True)


def risk_level(p):
    if p < 0.25:
        return "Low", "#10b981"
    if p < 0.50:
        return "Moderate", "#f59e0b"
    return "High", "#ef4444"


def fidelity_badge(r2):
    if r2 >= 0.5:
        return '<span class="badge good">Good local fit</span>'
    if r2 >= 0.2:
        return '<span class="badge mid">Moderate local fit</span>'
    return '<span class="badge low">Low local fit</span>'


def barplot(d, plot_title, n=10):
    items = sorted(d.items(), key=lambda kv: abs(kv[1]), reverse=True)[:n][::-1]
    labels = [k for k, _ in items]
    vals = [v for _, v in items]
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.barh(labels, vals, color=["#f43f5e" if v > 0 else "#6366f1" for v in vals], height=0.62)
    ax.axvline(0, color="#94a3b8", lw=1)
    pad = max(abs(v) for v in vals) * 0.02
    for y, v in enumerate(vals):
        ax.text(v + (pad if v >= 0 else -pad), y, f"{v:+.3f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=8, color="#475569")
    lim = max(abs(v) for v in vals) * 1.3
    ax.set_xlim(-lim, lim)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=8.5)
    ax.set_xlabel("Change in default probability", fontsize=9, color="#64748b")
    ax.set_title(plot_title, loc="left", fontweight="bold", fontsize=11, color="#1e293b")
    fig.patch.set_alpha(0)
    ax.set_facecolor("none")
    fig.tight_layout()
    return fig


# =====================================================================
# Example clients (fill the form with one click)
# =====================================================================
PRESETS = {
    "Typical client": dict(limit=140000, age=35, sex=2, edu=2, mar=2, pay=[0] * 6,
                           bill=[22000, 21000, 20000, 19000, 18000, 17000],
                           pamt=[2000, 2000, 1800, 1500, 1500, 1500]),
    "Low-risk client": dict(limit=300000, age=42, sex=1, edu=1, mar=1, pay=[-1] * 6,
                            bill=[5000, 4000, 6000, 3000, 5000, 4000],
                            pamt=[5000, 4000, 6000, 3000, 5000, 4000]),
    "High-risk client": dict(limit=30000, age=28, sex=1, edu=3, mar=2, pay=[2] * 6,
                             bill=[29000, 28500, 28000, 27000, 26000, 25000],
                             pamt=[0] * 6),
}


def apply_preset(name):
    p = PRESETS[name]
    st.session_state.update(w_limit=p["limit"], w_age=p["age"], w_sex=p["sex"],
                            w_edu=p["edu"], w_mar=p["mar"])
    for i in range(6):
        st.session_state[f"w_pay{i}"] = p["pay"][i]
        st.session_state[f"w_bill{i}"] = p["bill"][i]
        st.session_state[f"w_pamt{i}"] = p["pamt"][i]


if "w_limit" not in st.session_state:
    apply_preset("Typical client")

# =====================================================================
# Sidebar
# =====================================================================
with st.sidebar:
    st.markdown("### About this app")
    st.write("This tool predicts the chance that a credit card client will miss next month's payment, "
             "and explains the prediction with two methods: **LIME** and **SHAP**.")
    st.markdown("**How to use it**")
    st.write("1. Pick an example client or fill in the form.")
    st.write("2. Press **Predict & explain**.")
    st.write("3. Browse the result tabs.")
    st.markdown("**Colours in the charts**")
    st.markdown('<span class="chip up">raises risk</span><span class="chip down">lowers risk</span>',
                unsafe_allow_html=True)
    st.caption("Trained on 2005 Taiwan data. For learning only, not for real credit decisions.")

# =====================================================================
# Hero (with a decorative credit card)
# =====================================================================
NFC = '<div class="cc-nfc"><span></span><span></span><span></span></div>'
st.markdown(
    '<div class="hero"><div class="hero-text"><h1>Credit Card Default Risk Explainer</h1>'
    '<p>Enter a client’s details to see the predicted risk of missing next month’s payment, '
    'and understand <b>why</b> the model predicts it.</p>'
    '<span class="pill">Black-box model</span><span class="pill">LIME</span>'
    '<span class="pill">SHAP</span><span class="pill">Output scale: probability</span></div>'
    '<div class="cc-wrap"><div class="cc back"></div>'
    '<div class="cc"><div class="cc-top"><div class="cc-chip"></div>' + NFC +
    '<div class="cc-brand">RISK EXPLAINER</div></div>'
    '<div class="cc-number"><span>••••</span><span>••••</span><span>••••</span><span>2005</span></div>'
    '<div class="cc-bottom"><div><div class="cc-lbl">CARD HOLDER</div><div class="cc-val">CLIENT PROFILE</div></div>'
    '<div><div class="cc-lbl">DATA PERIOD</div><div class="cc-val">04/05 - 09/05</div></div></div></div></div></div>',
    unsafe_allow_html=True)

# =====================================================================
# Input form
# =====================================================================
title("1 · Client details", "Start from an example, or type your own values.")
b1, b2, b3, _ = st.columns([1, 1, 1, 3])
for col, name in zip((b1, b2, b3), PRESETS):
    col.button(name, on_click=apply_preset, args=(name,), key=f"btn_{name}")

with st.form("client"):
    t1, t2, t3 = st.tabs(["Client profile", "Repayment history", "Bills & payments"])
    with t1:
        c1, c2, c3, c4, c5 = st.columns(5)
        limit_bal = c1.number_input("Credit limit (NT$)", 10000, 1000000, step=10000, key="w_limit")
        age = c2.number_input("Age", 18, 100, key="w_age")
        sex = c3.selectbox("Sex", list(SEX), format_func=SEX.get, key="w_sex")
        education = c4.selectbox("Education", list(EDU), format_func=EDU.get, key="w_edu")
        marriage = c5.selectbox("Marital status", list(MAR), format_func=MAR.get, key="w_mar")
    with t2:
        st.caption(PAY_HELP + "  (most recent month first)")
        cols = st.columns(6)
        pay = [cols[i].selectbox(MONTHS[i], list(range(-2, 9)), key=f"w_pay{i}") for i in range(6)]
    with t3:
        st.caption("Bill statement amounts (NT$), most recent month first")
        cols = st.columns(6)
        bill = [cols[i].number_input(MONTHS[i], -350000, 1000000, step=1000, key=f"w_bill{i}") for i in range(6)]
        st.caption("Amounts the client paid (NT$), most recent month first")
        cols = st.columns(6)
        pamt = [cols[i].number_input(MONTHS[i], 0, 1000000, step=500, key=f"w_pamt{i}") for i in range(6)]
    submitted = st.form_submit_button("Predict & explain")

# =====================================================================
# Compute (only when the button is pressed) and keep in session state
# =====================================================================
if submitted:
    warns = []
    if not (21 <= age <= 79):
        warns.append("Age is outside the range seen in training (21 to 79). Treat the prediction with caution.")
    if limit_bal > 0 and max(bill) > 2 * limit_bal:
        warns.append("A bill amount is far above the credit limit. Please double-check the inputs.")

    row = {"limit_bal": limit_bal, "sex": sex, "education": education, "marriage": marriage, "age": age}
    for i in range(6):
        row[f"pay_{i+1}"] = pay[i]
        row[f"bill_amt{i+1}"] = bill[i]
        row[f"pay_amt{i+1}"] = pamt[i]
    x = pd.Series(row)[FEATURES]   # same column order as training

    with st.spinner("Computing explanations..."):
        lime_res = lime_explain(lime_exp, model, x)
        shap_res = shap_explain(shap_exp, model, x)
        agree = agreement(lime_res["weights"], shap_res["values"])
    st.session_state["result"] = dict(x=x, lime=lime_res, shap=shap_res, agree=agree, warns=warns)

res = st.session_state.get("result")

if res is None:
    st.markdown('<div class="note">Choose an example client or enter details above, then press '
                '<b>Predict & explain</b> to see the prediction and its explanations.</div>',
                unsafe_allow_html=True)
else:
    x, lime_res, shap_res, agree = res["x"], res["lime"], res["shap"], res["agree"]
    for w in res["warns"]:
        st.warning(w)

    p = lime_res["model_pred"]
    level, color = risk_level(p)
    lime_lab = {label(f, x): w for f, w in lime_res["weights"].items()}
    shap_lab = {label(f, x): v for f, v in shap_res["values"].items()}

    title("2 · Results")
    tabs = st.tabs(["Overview", "LIME", "SHAP", "Agreement", "In plain language"])

    # ---------------- Overview ----------------
    with tabs[0]:
        pos = min(max(p * 100, 2), 98)
        st.markdown(
            f'<div class="cc-result" style="--grad:{LEVEL_GRAD[level]}">'
            f'<div class="cc-top"><div class="cc-chip"></div>{NFC}<div class="cc-brand">MODEL RISK SCORE</div></div>'
            f'<div class="cc-score">{p:.1%}</div>'
            f'<div class="cc-level">{level} risk · probability scale</div>'
            f'<div class="meter-wrap"><div class="meter-track"><div class="meter-marker" style="--pos:{pos:.1f}%"></div></div>'
            f'<div class="meter-scale"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div></div></div>',
            unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3)
        m1.markdown(card("Risk level", level, "Low < 25% · Moderate 25-50% · High ≥ 50%", 0.1, color), unsafe_allow_html=True)
        m2.markdown(card("Predicted class", "Default" if p >= 0.5 else "No default", "Using a 0.5 probability threshold", 0.2, "#6366f1"), unsafe_allow_html=True)
        m3.markdown(card("Average client", f"{shap_res['base']:.1%}", "Model's baseline (SHAP expected value)", 0.3, "#8b5cf6"), unsafe_allow_html=True)

        s = shap_res["values"]
        up = [f for f, v in sorted(s.items(), key=lambda kv: kv[1], reverse=True) if v > 0][:3]
        down = [f for f, v in sorted(s.items(), key=lambda kv: kv[1]) if v < 0][:3]
        st.markdown("**Biggest drivers (from SHAP)**")
        chips = "".join(f'<span class="chip up">+ {label(f, x)}</span>' for f in up)
        chips += "".join(f'<span class="chip down">− {label(f, x)}</span>' for f in down)
        st.markdown(chips or "No strong drivers.", unsafe_allow_html=True)
        st.caption("+ raises the predicted risk · − lowers it")

    # ---------------- LIME ----------------
    with tabs[1]:
        title("LIME: a simple local approximation", "LIME fits a straight-line model around this one client and reads off its weights.")
        cc, cd = st.columns([3, 2], gap="large")
        with cc:
            fig = barplot(lime_lab, "LIME: effect on default probability")
            st.pyplot(fig)
            plt.close(fig)
        with cd:
            st.markdown(card("Local fidelity (weighted R²)", f"{lime_res['r2']:.3f}",
                             fidelity_badge(lime_res["r2"]) + " (rule of thumb: ≥ 0.5 good, < 0.2 low)", 0.1), unsafe_allow_html=True)
            st.markdown(card("Black-box prediction", f"{lime_res['model_pred']:.4f}", "What the real model says", 0.2), unsafe_allow_html=True)
            st.markdown(card("LIME surrogate prediction", f"{lime_res['local_pred']:.4f}",
                             f"Difference: {abs(lime_res['model_pred'] - lime_res['local_pred']):.4f}", 0.3), unsafe_allow_html=True)

    # ---------------- SHAP ----------------
    with tabs[2]:
        title("SHAP: each feature’s share of the prediction", "Baseline + all feature effects = the model’s output.")
        cc, cd = st.columns([3, 2], gap="large")
        with cc:
            fig = barplot(shap_lab, "SHAP: effect on default probability")
            st.pyplot(fig)
            plt.close(fig)
        with cd:
            st.markdown(card("Output scale", shap_res["scale"].capitalize(), "SHAP and LIME both explain the predicted probability", 0.1), unsafe_allow_html=True)
            st.markdown(card("Baseline (expected value)", f"{shap_res['base']:.4f}", "Average prediction on the background data", 0.2), unsafe_allow_html=True)
            st.markdown(card("Reconstructed output", f"{shap_res['reconstructed']:.4f}", "Baseline + sum of SHAP values", 0.3), unsafe_allow_html=True)
            st.markdown(card("Absolute reconstruction error", f"{shap_res['abs_error']:.6f}", "Gap to the model’s actual output", 0.4), unsafe_allow_html=True)

    # ---------------- Agreement ----------------
    with tabs[3]:
        title("Do LIME and SHAP agree?", "Green chips are features that appear in both top-3 lists.")
        shared = set(agree["shared"])
        chip = lambda f: f'<span class="chip {"shared" if f in shared else ""}">{PRETTY[f]}</span>'
        a1, a2 = st.columns(2)
        a1.markdown('<div class="card"><div class="label">Top 3 by LIME</div><div style="margin-top:.5rem">'
                    + "".join(chip(f) for f in agree["top_lime"]) + "</div></div>", unsafe_allow_html=True)
        a2.markdown('<div class="card"><div class="label">Top 3 by SHAP</div><div style="margin-top:.5rem">'
                    + "".join(chip(f) for f in agree["top_shap"]) + "</div></div>", unsafe_allow_html=True)
        g1, g2 = st.columns(2)
        g1.markdown(card("Top-3 agreement", f"{agree['top3_agreement']:.2f}", f"{len(shared)} of 3 features shared", 0.1, "#10b981"), unsafe_allow_html=True)
        da = agree["directional_agreement"]
        g2.markdown(card("Directional agreement", "n/a" if da is None else f"{da:.2f}",
                         "Share of common features where both methods push the same way", 0.2, "#6366f1"), unsafe_allow_html=True)

        rows = []
        for f in FEATURES:
            lw, sv = lime_res["weights"][f], shap_res["values"][f]
            rows.append({"Feature": PRETTY[f], "Value": show_val(f, x[f]), "LIME rule": lime_res["desc"][f],
                         "LIME weight": round(lw, 4), "SHAP value": round(sv, 4),
                         "Same direction?": "Yes" if (lw > 0) == (sv > 0) else "No",
                         "_size": max(abs(lw), abs(sv))})
        tbl = pd.DataFrame(rows).sort_values("_size", ascending=False).head(10).drop(columns="_size")
        with st.expander("See the 10 largest features side by side"):
            st.dataframe(tbl, hide_index=True, width="stretch")

    # ---------------- Plain language (bank statement style) ----------------
    with tabs[4]:
        s = shap_res["values"]
        base = shap_res["base"]
        order = sorted(s.items(), key=lambda kv: abs(kv[1]), reverse=True)
        top, rest = order[:7], order[7:]

        rows_html, running, i = "", base, 0
        for f, v in top:
            running += v
            kind = "debit" if v > 0 else "credit"
            tag = "RISK ADDED" if v > 0 else "RISK REMOVED"
            rows_html += (f'<div class="st-row st-grid {kind}" style="animation-delay:{0.4 + i * 0.15:.2f}s">'
                          f'<div class="st-desc">{label(f, x)}<span class="st-tag">{tag}</span></div>'
                          f'<div class="st-amt">{v * 100:+.1f}</div><div class="st-bal">{running * 100:.1f}%</div></div>')
            i += 1
        if rest:
            rest_sum = sum(v for _, v in rest)
            running += rest_sum
            kind = "debit" if rest_sum > 0 else "credit"
            rows_html += (f'<div class="st-row st-grid {kind}" style="animation-delay:{0.4 + i * 0.15:.2f}s">'
                          f'<div class="st-desc">All {len(rest)} other features combined</div>'
                          f'<div class="st-amt">{rest_sum * 100:+.1f}</div><div class="st-bal">{running * 100:.1f}%</div></div>')
            i += 1
        t_close = 0.4 + i * 0.15
        rows_html += (f'<div class="st-row st-grid total" style="animation: rowIn .5s ease {t_close:.2f}s forwards, '
                      f'balancePulse 2.2s ease-in-out {t_close + 0.6:.2f}s 3;">'
                      f'<div class="st-desc">Closing risk score</div><div class="st-amt"></div>'
                      f'<div class="st-bal">{p * 100:.1f}%</div></div>')

        statement = (
            '<div class="stmt">'
            '<div class="stmt-head"><div><div class="stmt-title">RISK STATEMENT</div>'
            f'<div class="stmt-sub">Statement period: April to September 2005<br>'
            f'Account: client profile · credit limit {x["limit_bal"]:,.0f} NT dollars · age {x["age"]:.0f}</div></div>'
            '<div class="coins"><span class="coin"></span><span class="coin"></span><span class="coin"></span></div></div>'
            '<div class="stmt-summary">'
            f'<div class="stmt-box"><div class="l">Opening score · average client</div><div class="v">{base * 100:.1f}%</div></div>'
            f'<div class="stmt-box"><div class="l">Closing score · this client</div><div class="v">{p * 100:.1f}%</div></div></div>'
            '<div class="st-grid st-head"><div>Description</div><div>Change (pts)</div><div>Running score</div></div>'
            + rows_html +
            '<div class="stmt-foot"><div>Amounts are percentage points of the model’s risk score, from SHAP values. '
            'Red lines add risk and green lines remove it. Opening score plus all lines equals the closing score.</div>'
            f'<div class="stamp" style="--c:{color}; animation-delay:{t_close + 0.5:.2f}s">{level} risk</div></div>'
            '</div>')

        left, right = st.columns([3, 2], gap="large")
        with left:
            title("Your risk statement", "Each line shows how one factor moved the score away from the average client.")
            st.markdown(statement, unsafe_allow_html=True)
        with right:
            up = [f for f, v in sorted(s.items(), key=lambda kv: kv[1], reverse=True) if v > 0][:3]
            down = [f for f, v in sorted(s.items(), key=lambda kv: kv[1]) if v < 0][:3]
            text = (f"For this client, the model gives a risk score of <b>{p:.0%}</b> for missing next month’s payment, "
                    f"which we call <b>{level.lower()}</b> risk. An average client in the training data sits around {base:.0%}.<br><br>")
            if up:
                text += "<b>What pushed the risk up the most:</b> " + ", ".join(label(f, x) for f in up) + ".<br><br>"
            if down:
                text += "<b>What pulled the risk down the most:</b> " + ", ".join(label(f, x) for f in down) + ".<br><br>"
            if agree["top3_agreement"] >= 2 / 3:
                text += "Our two explanation methods mostly point to the same main factors, so the story above is fairly reliable."
            else:
                text += "Our two explanation methods pick out different main factors here, so treat the story above with extra care."
            title("In plain words")
            st.markdown(f'<div class="story">{text}</div>', unsafe_allow_html=True)
            st.markdown("<br>", unsafe_allow_html=True)
            st.markdown(
                '<div class="note"><b>Please keep in mind</b><br>'
                '• These explanations describe how the <i>model</i> behaves. They do not prove why a real person misses a payment.<br>'
                '• LIME and SHAP are approximations. They can disagree, especially when inputs are closely related, '
                'such as the monthly bill amounts.<br>'
                '• LIME draws random samples, so its details can change a little from run to run.<br>'
                '• The model learned from 2005 data from Taiwan. It should not be used for real credit decisions, '
                'and it uses personal details such as age and sex, which raises fairness concerns.<br>'
                '• The model was trained to catch defaulters, so its scores run higher than real default frequencies '
                '(about 22% of clients default). Read them as relative risk scores, not exact probabilities.</div>',
                unsafe_allow_html=True)

st.markdown('<div style="text-align:center;color:#64748b;font-size:.8rem;margin-top:2.5rem">'
            'Built for the Introduction to Machine Learning course · model and explainers are loaded from saved files and never retrained</div>',
            unsafe_allow_html=True)