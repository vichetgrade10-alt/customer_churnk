import sys
import types
import random
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent

MODEL_PATH = ROOT / "models" / "best_model.joblib"
RESULTS_PATH = ROOT / "results" / "seng_kudoum_logistic_regression.csv"
DATA_PATH = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


NUMERIC_COLS = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
CATEGORIES = {
    "gender": ["Female", "Male"],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "No phone service", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "No internet service", "Yes"],
    "OnlineBackup": ["No", "No internet service", "Yes"],
    "DeviceProtection": ["No", "No internet service", "Yes"],
    "TechSupport": ["No", "No internet service", "Yes"],
    "StreamingTV": ["No", "No internet service", "Yes"],
    "StreamingMovies": ["No", "No internet service", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": ["Bank transfer (automatic)", "Credit card (automatic)",
                      "Electronic check", "Mailed check"],
    "TenureGroup": ["New Customer", "Medium-Term Customer", "Long-Term Customer"],
}
RAW_COLUMNS = NUMERIC_COLS + [c for c in CATEGORIES if c != "TenureGroup"]


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)
    df["TenureGroup"] = pd.cut(
        df["tenure"].astype(float), bins=[-1, 12, 24, float("inf")],
        labels=CATEGORIES["TenureGroup"]).astype(str)
    return df[NUMERIC_COLS + list(CATEGORIES)]

# Register it under that name so joblib can find it.
clean_raw.__module__ = "src.churn_features"
_pkg = types.ModuleType("src")
_pkg.__path__ = []
_mod = types.ModuleType("src.churn_features")
_mod.clean_raw = clean_raw
sys.modules.setdefault("src", _pkg)
sys.modules.setdefault("src.churn_features", _mod)

st.set_page_config(page_title="Customer Churn Prediction - Christmas Edition",
                   layout="wide")

# THEME (CSS + decorations)  -  design only, no model logic here
CSS = """
@import url('https://fonts.googleapis.com/css2?family=Jost:wght@300;400;500;600&family=Playfair+Display:wght@500;600&display=swap');

:root{ --night:#071A14; --pine:#0E2A20; --ivory:#F6F1E7; --mute:#A8B9AE; --gold:#CDAE72;
  --cranberry:#8F1F2C; --line:rgba(205,174,114,.22); --panel:rgba(255,255,255,.035);
  --sans:'Jost','Futura','Century Gothic',sans-serif; --serif:'Playfair Display',Georgia,serif; }
html, body, .stApp, .stApp p, .stApp li, .stApp label, .stApp input, .stApp button,
.stApp h1, .stApp h5, .stApp div[data-baseweb]{ font-family:var(--sans); }
.stApp{ background:radial-gradient(1100px 500px at 80% -10%, rgba(143,31,44,.28), transparent 65%),
  linear-gradient(180deg,var(--night),var(--pine) 120%); color:var(--ivory); }
header[data-testid="stHeader"]{ background:transparent; }
.block-container{ padding-top:2rem; max-width:1240px; }
.stApp p, .stApp li, .stApp label{ color:var(--ivory); }
[data-testid="stWidgetLabel"] p{ color:#D9D0BC !important; font-size:.92rem; }
[data-testid="stCaptionContainer"] p{ color:var(--mute) !important; }
[data-testid="stAppDeployButton"], .stDeployButton{ display:none !important; }

.hero{ text-align:center; padding:34px 20px 30px; margin-bottom:22px;
  border-top:1px solid var(--gold); border-bottom:1px solid var(--line); position:relative; }
.hero::before{ content:""; position:absolute; left:0; right:0; top:4px; border-top:1px solid var(--line); }
.hero h1{ font-family:var(--serif) !important; font-weight:500; font-size:2.9rem; color:var(--ivory); margin:0; padding:0; }
.hero .rule{ width:64px; height:3px; background:var(--cranberry); margin:14px auto 12px; }
.hero .sub{ color:var(--mute); font-size:1.05rem; font-weight:300; }

.kpis{ display:grid; grid-template-columns:repeat(4,1fr); border:1px solid var(--line);
  background:var(--panel); margin-bottom:24px; }
.kpi{ padding:18px 22px; border-left:1px solid var(--line); }
.kpi:first-child{ border-left:0; }
.kpi .lb{ color:var(--mute); font-size:.9rem; }
.kpi .val{ font-size:2.1rem; font-weight:300; color:var(--gold); line-height:1.3; }
.kpi .sb{ color:var(--mute); font-size:.8rem; }
@media (max-width:900px){ .kpis{ grid-template-columns:repeat(2,1fr) !important; } .hero h1{ font-size:2rem; } }

[class*="st-key-card_"]{ background:var(--panel); border:1px solid var(--line); border-radius:4px;
  padding:20px 22px 12px; margin-bottom:16px; }
.sec{ border-bottom:1px solid var(--line); padding-bottom:10px; margin-bottom:8px; }
.sec .t{ font-size:1.2rem; font-weight:500; color:var(--ivory); }
.sec .d{ font-size:.85rem; color:var(--mute); }

div[data-baseweb="select"] > div{ background:rgba(0,0,0,.22) !important; border:1px solid var(--line) !important; border-radius:3px !important; }
div[data-baseweb="select"] > div:hover{ border-color:var(--gold) !important; }
div[data-baseweb="select"] *{ color:var(--ivory) !important; }
div[data-baseweb="select"] svg{ fill:var(--gold) !important; }
div[data-baseweb="popover"] > div, div[data-baseweb="popover"] ul{ background:var(--pine) !important; }
div[data-baseweb="popover"] li{ color:var(--ivory) !important; }
div[data-baseweb="popover"] li:hover{ background:rgba(205,174,114,.16) !important; }
[data-testid="stSliderThumbValue"]{ color:var(--gold) !important; }
[data-baseweb="slider"] [role="slider"]{ background:var(--gold) !important; }
[data-testid="stFileUploaderDropzone"]{ background:var(--panel); border:1px dashed var(--line); }

.stButton > button, .stDownloadButton > button{ background:var(--cranberry); color:var(--ivory) !important;
  border:1px solid var(--gold); border-radius:3px; font-weight:500; padding:.65rem 1.1rem; transition:background .2s; }
.stButton > button:hover, .stDownloadButton > button:hover{ background:#A82737; border-color:var(--ivory); }
.stButton > button p, .stDownloadButton > button p{ color:var(--ivory) !important; }
.stButton > button:focus-visible{ outline:2px solid var(--ivory); outline-offset:2px; }

[data-testid="stSidebar"]{ background:#05140F; border-right:1px solid var(--line); }
[data-testid="stSidebar"] .side-title{ font-family:var(--serif); font-size:1.4rem; color:var(--gold); }
.sidebox{ border-top:1px solid var(--line); border-bottom:1px solid var(--line); padding:12px 0; margin:8px 0 12px;
  font-size:.9rem; color:#D5DDD6; }
.sidebox b{ color:var(--gold); font-weight:500; }
.mrow{ display:grid; grid-template-columns:1fr 1fr; gap:1px; background:var(--line); border:1px solid var(--line); }
.mini{ background:#081A14; padding:9px 12px; }
.mini .l{ font-size:.8rem; color:var(--mute); }
.mini .v{ font-size:1.35rem; color:var(--gold); }

.result{ display:flex; gap:20px; align-items:center; justify-content:space-between; padding:24px;
  margin:12px 0 16px; border:1px solid var(--line); border-top:3px solid var(--c,var(--gold)); background:var(--panel); }
.result.churn{ --c:#D2545F; background:rgba(143,31,44,.22); }
.result.stay{ --c:#CDAE72; }
.result .left{ flex:1; min-width:0; }
.result .tag{ color:var(--c); font-size:.9rem; font-weight:500; }
.result .ttl{ font-family:var(--serif); font-size:1.65rem; color:var(--ivory); margin:4px 0 6px; }
.ring{ flex:none; width:128px; height:128px; border-radius:50%; position:relative; display:grid; place-items:center;
  text-align:center; background:conic-gradient(var(--c) calc(var(--p)*1%), rgba(255,255,255,.1) 0); }
.ring::before{ content:""; position:absolute; inset:7px; border-radius:50%; background:var(--night); }
.ring .in{ position:relative; }
.ring .pc{ font-size:1.6rem; color:var(--ivory); }
.ring .pl{ font-size:.66rem; color:var(--mute); max-width:90px; line-height:1.2; }
.split{ margin:12px 0 4px; }
.bar{ position:relative; display:flex; height:6px; background:rgba(255,255,255,.1); }
.bar .st{ background:var(--gold); } .bar .ch{ background:#B73A47; }
.bar .mid{ position:absolute; left:50%; top:-4px; bottom:-4px; width:1px; background:var(--ivory); }
.legend{ display:flex; justify-content:space-between; font-size:.82rem; margin-top:8px; }
.legend .th{ color:var(--mute); }
.scale{ display:grid; grid-template-columns:repeat(3,1fr); margin-top:12px; border:1px solid var(--line); }
.seg{ text-align:center; padding:7px 4px; font-size:.85rem; color:var(--mute); }
.seg small{ display:block; font-size:.72rem; }
.seg.on{ background:var(--ivory); color:var(--night); font-weight:600; }
.chips{ margin:2px 0 12px; }
.chip{ display:flex; justify-content:space-between; gap:12px; padding:7px 0; font-size:.88rem;
  border-bottom:1px solid var(--line); color:var(--ivory); }
.chip.up b{ color:#EE8B93; font-weight:500; } .chip.down b{ color:#8FCBA8; font-weight:500; }
.ptitle{ color:var(--gold); font-size:1rem; font-weight:500; margin:10px 0 2px; }
.empty{ text-align:center; padding:34px 18px; color:var(--mute); width:100%; }

.stTabs [data-baseweb="tab-list"]{ gap:28px; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"]{ color:var(--mute); padding:8px 0; }
.stTabs [aria-selected="true"], .stTabs [aria-selected="true"] p{ color:var(--gold) !important; }
.stTabs [data-baseweb="tab-highlight"]{ background:var(--gold) !important; }

.snow{ position:fixed; top:-10px; border-radius:50%; background:#fff; opacity:.3; pointer-events:none; z-index:0;
  animation:fall linear infinite; }
@keyframes fall{ to{ transform:translate(20px,105vh); } }
@media (prefers-reduced-motion:reduce){ .snow{ display:none; } }
"""

random.seed(11)
SNOW = "".join(
    f'<div class="snow" style="left:{random.randint(0, 100)}vw;width:{(w := random.randint(2, 4))}px;height:{w}px;'
    f'animation-duration:{random.randint(14, 26)}s;animation-delay:-{random.randint(0, 25)}s;"></div>'
    for _ in range(30)
)
st.markdown(f"<style>{CSS}</style>{SNOW}", unsafe_allow_html=True)

# MODEL + DATA (unchanged logic)
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        st.error(
            f"Model file not found: `{MODEL_PATH}`. "
            "Place `best_model.joblib` in the `models` folder."
        )
        st.stop()
    try:
        return joblib.load(MODEL_PATH)
    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        st.stop()


@st.cache_data
def load_scores():
    return pd.read_csv(RESULTS_PATH).iloc[0] if RESULTS_PATH.exists() else None


@st.cache_data
def load_dataset_stats():

    if not DATA_PATH.exists():
        return None
    d = pd.read_csv(DATA_PATH, usecols=["Churn"])
    return len(d), 1 - (d["Churn"] == "Yes").mean()


model = load_model()

# Example customers (for the live demo)
DEFAULTS = dict(
    gender="Female", SeniorCitizen="No", Partner="No", Dependents="No",
    tenure=12, MonthlyCharges=70.0, PhoneService="Yes", MultipleLines="No",
    InternetService="DSL", OnlineSecurity="No", OnlineBackup="No",
    DeviceProtection="No", TechSupport="No", StreamingTV="No",
    StreamingMovies="No", Contract="Month-to-month", PaperlessBilling="Yes",
    PaymentMethod="Electronic check",
)
EXAMPLES = {
    "Custom (set your own)": {},
    "1. New fiber customer, month-to-month (high risk)": dict(
        tenure=2, MonthlyCharges=89.9, InternetService="Fiber optic",
        MultipleLines="Yes", StreamingTV="Yes", StreamingMovies="Yes",
        Contract="Month-to-month", PaymentMethod="Electronic check"),
    "2. Loyal family on a 2-year contract (low risk)": dict(
        Partner="Yes", Dependents="Yes", tenure=60, MonthlyCharges=64.5,
        OnlineSecurity="Yes", OnlineBackup="Yes", TechSupport="Yes",
        Contract="Two year", PaperlessBilling="No",
        PaymentMethod="Bank transfer (automatic)"),
    "3. Mid-tenure, 1-year contract, no support (borderline)": dict(
        tenure=18, MonthlyCharges=74.0, InternetService="Fiber optic",
        Contract="One year", PaymentMethod="Credit card (automatic)"),
}

for k, v in DEFAULTS.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("predicted", False)


def load_example():
    ex = EXAMPLES[st.session_state["example_choice"]]
    if st.session_state["example_choice"] != "Custom (set your own)":
        for k, v in {**DEFAULTS, **ex}.items():
            st.session_state[k] = v
        st.session_state["predicted"] = True  # show the result right away in the demo


# Helpers (unchanged)
def explain(row: pd.DataFrame, top_n: int = 5):
    enc = model.named_steps["encode"].transform(model.named_steps["clean"].transform(row))
    z = model.named_steps["scaler"].transform(enc)[0]
    coef = model.named_steps["model"].coef_[0]
    names = model.named_steps["encode"].get_feature_names_out()
    names = [n.split("__", 1)[1] for n in names]
    contrib = pd.Series(coef * z, index=names)
    contrib = contrib[contrib.abs() >= 0.05]
    # Label dummies by what is TRUE for this customer
    labels = {}
    for n, v in zip(names, enc[0]):
        if n in NUMERIC_COLS:
            labels[n] = f"{n} = {v:g}"
        else:
            col, level = n.split("_", 1)
            labels[n] = f"{col}: {level}" if v == 1 else f"{col}: not {level}"
    contrib.index = [labels[n] for n in contrib.index]
    return contrib.nlargest(top_n), contrib.nsmallest(top_n)


def nice(name: str) -> str:
    return name


def risk_band(p: float):
    if p >= 0.65:
        return "High risk"
    if p >= 0.40:
        return "Medium risk"
    return "Low risk"


def advice(top_up: pd.Series) -> list[str]:
    tips = {
        "Contract_One year": "Offer a discount to move them to a 1- or 2-year contract.",
        "Contract_Two year": "Offer a discount to move them to a 1- or 2-year contract.",
        "tenure": "Run an onboarding / early-life program: check-in calls and welcome offers.",
        "TenureGroup_Medium-Term Customer": "Run an onboarding / early-life program: check-in calls and welcome offers.",
        "TenureGroup_Long-Term Customer": "Run an onboarding / early-life program: check-in calls and welcome offers.",
        "InternetService_Fiber optic": "Check fiber service quality and price; offer a speed or price review.",
        "PaymentMethod_Electronic check": "Encourage automatic payment (bank transfer or card) with a small credit.",
        "OnlineSecurity_Yes": "Bundle free online security / tech support trial.",
        "TechSupport_Yes": "Bundle free online security / tech support trial.",
        "MonthlyCharges": "Review the plan price; offer a better-value bundle.",
        "TotalCharges": "Review the plan price; offer a better-value bundle.",
        "PaperlessBilling_Yes": "Make billing clear and simple; send a friendly usage summary.",
        "SeniorCitizen": "Offer a dedicated support line for senior customers.",
    }
    out = []
    for feat in top_up.index:
        key = feat.replace(": not ", "_").replace(": ", "_").split(" = ")[0]
        t = tips.get(key) or tips.get(key.replace("not ", ""))
        if t and t not in out:
            out.append(t)
    return out[:3]


# Small HTML helpers (design only)
def section(title, desc):
    st.markdown(f'<div class="sec"><div class="t">{title}</div><div class="d">{desc}</div></div>',
                unsafe_allow_html=True)


def kpi(label, value, sub):
    return (f'<div class="kpi"><div class="lb">{label}</div>'
            f'<div class="val">{value}</div><div class="sb">{sub}</div></div>')

# SIDEBAR
scores = load_scores()
with st.sidebar:
    st.markdown('<div class="side-title">Churn Intelligence</div>', unsafe_allow_html=True)
    st.caption("Christmas edition, Group 4")
    st.markdown('<div class="sidebox"><b>Project</b><br>Customer churn prediction for a telecom company '
                '(IBM Telco dataset). Final Machine Learning project.</div>', unsafe_allow_html=True)

    st.markdown("##### Try an example")
    st.selectbox("Pick a customer profile", list(EXAMPLES), key="example_choice")
    st.button("Load this example", on_click=load_example, use_container_width=True)

    st.markdown("##### Model information")
    st.markdown('<div class="sidebox"><b>Logistic Regression</b><br>C = 0.01, balanced classes<br>'
                'Saved as one scikit-learn Pipeline (preprocessing + model).</div>', unsafe_allow_html=True)
    if scores is not None:
        st.caption("Held-out test set (1,409 customers)")
        st.markdown(
            '<div class="mrow">'
            f'<div class="mini"><div class="l">Recall</div><div class="v">{scores["Recall"]:.2f}</div></div>'
            f'<div class="mini"><div class="l">ROC-AUC</div><div class="v">{scores["ROC-AUC"]:.2f}</div></div>'
            f'<div class="mini"><div class="l">F1</div><div class="v">{scores["Test F1"]:.2f}</div></div>'
            f'<div class="mini"><div class="l">Precision</div><div class="v">{scores["Precision"]:.2f}</div></div>'
            '</div>', unsafe_allow_html=True)
    st.caption("The model catches about 8 in 10 customers who really churn, at the cost "
               "of some false alarms (precision about 0.5), a sensible trade-off when "
               "a retention offer is cheaper than losing a customer.")


# HERO + KPI SLOT

st.markdown(
    '<div class="hero"><h1>Customer Churn Prediction</h1><div class="rule"></div>'
    '<div class="sub">The holiday edition: see who may leave, and what could keep them.</div></div>',
    unsafe_allow_html=True)

kpi_slot = st.empty()  # filled after the prediction is computed

tab_single, tab_batch = st.tabs(["Single customer", "Upload CSV (batch)"])

# SINGLE CUSTOMER

with tab_single:
    left, right = st.columns([3, 2], gap="large")

    with left:
        with st.container(key="card_profile"):
            section("Customer Profile", "Who is the customer?")
            a, b = st.columns(2)
            gender = a.selectbox("Gender", ["Female", "Male"], key="gender")
            senior = b.selectbox("Senior citizen", ["No", "Yes"], key="SeniorCitizen")
            partner = a.selectbox("Has partner", ["No", "Yes"], key="Partner")
            dependents = b.selectbox("Has dependents", ["No", "Yes"], key="Dependents")

        with st.container(key="card_account"):
            section("Account Information", "How long and how much?")
            tenure = st.slider("Tenure (months with the company)", 0, 72, key="tenure",
                               help="Short tenure is one of the strongest churn signals.")
            monthly = st.slider("Monthly charges ($)", 18.0, 120.0, step=0.5, key="MonthlyCharges")
            total = round(tenure * monthly, 2)
            st.caption(f"Total charges estimated as tenure x monthly = **${total:,.2f}**")

        with st.container(key="card_services"):
            section("Internet & Phone Services", "Which services does the customer use?")
            a, b = st.columns(2)
            phone = a.selectbox("Phone service", ["Yes", "No"], key="PhoneService")
            if phone == "Yes":
                lines = b.selectbox("Multiple lines", ["No", "Yes"], key="MultipleLines")
            else:
                lines = "No phone service"
                b.selectbox("Multiple lines", ["No phone service"], disabled=True, key="ml_disabled")
            internet = a.selectbox("Internet service", ["DSL", "Fiber optic", "No"], key="InternetService")

            addons = {}
            labels = {"OnlineSecurity": "Online security", "OnlineBackup": "Online backup",
                      "DeviceProtection": "Device protection", "TechSupport": "Tech support",
                      "StreamingTV": "Streaming TV", "StreamingMovies": "Streaming movies"}
            cols = st.columns(3)
            for i, (k, lab) in enumerate(labels.items()):
                if internet == "No":
                    addons[k] = "No internet service"
                else:
                    addons[k] = cols[i % 3].selectbox(lab, ["No", "Yes"], key=k)
            if internet == "No":
                st.caption("No internet service, so internet add-ons are set automatically.")

        with st.container(key="card_contract"):
            section("Contract & Payment Information", "How does the customer pay?")
            a, b, c = st.columns(3)
            contract = a.selectbox("Contract", ["Month-to-month", "One year", "Two year"], key="Contract",
                                   help="Longer contracts usually mean lower churn.")
            paperless = b.selectbox("Paperless billing", ["Yes", "No"], key="PaperlessBilling")
            payment = c.selectbox("Payment method", CATEGORIES["PaymentMethod"], key="PaymentMethod")

    # ---- prediction logic (unchanged) ----
    row = pd.DataFrame([{
        "SeniorCitizen": 1 if senior == "Yes" else 0, "tenure": tenure,
        "MonthlyCharges": monthly, "TotalCharges": total, "gender": gender,
        "Partner": partner, "Dependents": dependents, "PhoneService": phone,
        "MultipleLines": lines, "InternetService": internet, **addons,
        "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
    }])[RAW_COLUMNS]

    prob = float(model.predict_proba(row)[0, 1])
    pred = int(model.predict(row)[0])
    band = risk_band(prob)
    up, down = explain(row)

    with right:
        if st.button("Predict churn risk", use_container_width=True, type="primary"):
            st.session_state["predicted"] = True

        if not st.session_state["predicted"]:
            st.markdown('<div class="result stay" style="justify-content:center"><div class="empty">'
                        '<b>Your prediction will appear here</b><br>'
                        'Fill in the customer details, then press <b>Predict churn risk</b>.'
                        '</div></div>', unsafe_allow_html=True)
        else:
            keep = 1 - prob
            active = 0 if prob < 0.40 else (1 if prob < 0.65 else 2)
            scale = "".join(
                f'<div class="seg c{i}{" on" if i == active else ""}">{n}<small>{r}</small></div>'
                for i, (n, r) in enumerate([("Low", "&lt; 40%"), ("Medium", "40-65%"), ("High", "&ge; 65%")]))
            visual = (
                '<div class="split"><div class="bar">'
                f'<div class="st" style="width:{keep * 100:.1f}%"></div>'
                f'<div class="ch" style="width:{prob * 100:.1f}%"></div><div class="mid"></div></div>'
                f'<div class="legend"><span>Stay {keep:.1%}</span><span class="th">50% line</span>'
                f'<span>Churn {prob:.1%}</span></div></div>'
                f'<div class="scale">{scale}</div>')

            if pred == 1:
                title = "High Churn Risk" if prob >= 0.65 else "Elevated Churn Risk"
                st.markdown(
                    f'<div class="result churn"><div class="left"><div class="tag">{band}</div>'
                    f'<div class="ttl">{title}</div>{visual}</div>'
                    f'<div class="ring" style="--p:{prob * 100:.1f}"><div class="in">'
                    f'<div class="pc">{prob:.1%}</div><div class="pl">churn probability</div></div></div></div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    f'<div class="result stay"><div class="left"><div class="tag">{band}</div>'
                    f'<div class="ttl">Customer Likely to Stay</div>{visual}</div>'
                    f'<div class="ring" style="--p:{keep * 100:.1f}"><div class="in">'
                    f'<div class="pc">{keep:.1%}</div><div class="pl">retention probability</div></div></div></div>',
                    unsafe_allow_html=True)

            with st.container(key="card_drivers"):
                st.markdown('<div class="ptitle">What pushes this customer toward churn</div>', unsafe_allow_html=True)
                chips = "".join(f'<span class="chip up">{nice(n)}<b>+{v:.2f}</b></span>' for n, v in up[up > 0].items())
                st.markdown(f'<div class="chips">{chips or "<span class=chip>None</span>"}</div>', unsafe_allow_html=True)
                if (down < 0).any():
                    st.markdown('<div class="ptitle">What keeps this customer</div>', unsafe_allow_html=True)
                    chips = "".join(f'<span class="chip down">{nice(n)}<b>{v:.2f}</b></span>'
                                    for n, v in down[down < 0].items())
                    st.markdown(f'<div class="chips">{chips}</div>', unsafe_allow_html=True)
                if prob >= 0.40:
                    tips = advice(up[up > 0])
                    if tips:
                        st.markdown('<div class="ptitle">Suggested retention actions</div>', unsafe_allow_html=True)
                        for t in tips:
                            st.write(f"- {t}")

    #KPI cards (real values only)
    ds = load_dataset_stats()
    cards = [
        kpi("Total customers", f"{ds[0]:,}" if ds else "n/a", "in the Telco dataset"),
        kpi("Model accuracy", f"{scores['Accuracy']:.1%}" if scores is not None else "n/a",
            "on the held-out test set"),
        kpi("Churn probability",
            f"{prob:.1%}" if st.session_state["predicted"] else "Pending",
            ("above 50%: likely to churn" if pred == 1 else "below 50%: likely to stay")
            if st.session_state["predicted"] else "press Predict"),
        kpi("Retention rate", f"{ds[1]:.1%}" if ds else "n/a", "historical, in the dataset"),
    ]
    kpi_slot.markdown(f'<div class="kpis">{"".join(cards)}</div>', unsafe_allow_html=True)

# BATCH CSV (logic unchanged)

with tab_batch:
    with st.container(key="card_batch"):
        section("Predict for every row of a CSV", "Score a whole customer list at once")
        st.write("Columns needed (same names as the Telco dataset): "
                 + ", ".join(f"`{c}`" for c in RAW_COLUMNS) + ". Extra columns "
                 "(e.g. `customerID`, `Churn`) are kept and ignored by the model.")
        sample = ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
        if sample.exists():
            st.download_button("Download a sample file (first 20 customers)",
                               pd.read_csv(sample).head(20).to_csv(index=False),
                               "sample_customers.csv", "text/csv")
        up_file = st.file_uploader("Upload CSV", type="csv")
        if up_file is not None:
            df = pd.read_csv(up_file)
            missing = [c for c in RAW_COLUMNS if c not in df.columns]
            if missing:
                st.error(f"Missing columns: {', '.join(missing)}")
            else:
                try:
                    p = model.predict_proba(df[RAW_COLUMNS])[:, 1]
                except Exception as e:  # unknown category, bad values, ...
                    st.error(f"Could not score the file: {e}")
                else:
                    out = df.copy()
                    out["churn_probability"] = np.round(p, 4)
                    out["prediction"] = np.where(p >= 0.5, "Churn", "Stay")
                    out["risk_level"] = [risk_band(x) for x in p]
                    st.markdown(
                        '<div class="kpis" style="grid-template-columns:repeat(3,1fr)">'
                        + kpi("Customers", f"{len(out):,}", "in this file")
                        + kpi("Predicted to churn", f"{(p >= 0.5).sum():,}", "probability >= 50%")
                        + kpi("Average churn probability", f"{p.mean():.1%}", "across the file")
                        + '</div>', unsafe_allow_html=True)
                    st.dataframe(out.sort_values("churn_probability", ascending=False),
                                 use_container_width=True, hide_index=True)
                    st.download_button("Download predictions", out.to_csv(index=False),
                                       "churn_predictions.csv", "text/csv")