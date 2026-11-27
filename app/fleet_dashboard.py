
import streamlit as st
import pandas as pd
import requests
from pathlib import Path
from datetime import datetime

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="AERO MONITOR | Fleet Command",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"
DATA_PATH = Path("data/raw/test_FD001.txt")

# --------------------------------------------------
# PREMIUM AEROSPACE THEME
# --------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: linear-gradient(135deg, #091321 0%, #101E33 100%);
    color: #EAF2FF;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #0C192A;
    border-right: 1px solid #263B55;
}

[data-testid="stSidebar"] * {
    color: #EAF2FF;
}

.main .block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1500px;
}

h1, h2, h3 {
    color: #F2F7FF !important;
    font-weight: 700 !important;
}

p, label {
    color: #A9BCD4;
}

.hero {
    background: linear-gradient(110deg, #142B48, #123D57);
    border: 1px solid #28516C;
    border-radius: 18px;
    padding: 26px;
    margin-bottom: 24px;
}

.hero-title {
    color: #FFFFFF;
    font-size: 29px;
    font-weight: 800;
    letter-spacing: 1px;
}

.hero-subtitle {
    color: #A9D9EC;
    font-size: 13px;
    margin-top: 8px;
}

.status-pill {
    background: #123D38;
    color: #55E2B0;
    border: 1px solid #247B65;
    border-radius: 30px;
    padding: 8px 14px;
    font-size: 12px;
    font-weight: 700;
}

.metric-card {
    background: linear-gradient(145deg, #172B44, #122238);
    border: 1px solid #2A405C;
    border-radius: 16px;
    padding: 20px;
    min-height: 125px;
    box-shadow: 0 5px 20px rgba(0,0,0,0.15);
}

.metric-label {
    color: #9FB4CC;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 1px;
}

.metric-value {
    color: #F4F8FF;
    font-size: 32px;
    font-weight: 800;
    margin-top: 12px;
}

.metric-low .metric-value { color: #42D6A4; }
.metric-medium .metric-value { color: #F4C45E; }
.metric-high .metric-value { color: #FF6878; }

.section-heading {
    color: #EAF3FF;
    font-size: 19px;
    font-weight: 700;
    margin-top: 30px;
    margin-bottom: 14px;
}

.info-card {
    background: #142840;
    border: 1px solid #2B4662;
    padding: 20px;
    border-radius: 15px;
}

.alert-card {
    background: #351D2A;
    border: 1px solid #873C50;
    border-radius: 14px;
    padding: 18px;
    color: #FF9AA8;
}

.success-card {
    background: #12352F;
    border: 1px solid #28745F;
    border-radius: 14px;
    padding: 18px;
    color: #68E2B5;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #2A405C;
    border-radius: 12px;
}

.stButton > button,
.stDownloadButton > button {
    background: linear-gradient(90deg, #087FAD, #13A7C7);
    color: white;
    border: none;
    border-radius: 10px;
    font-weight: 700;
    min-height: 42px;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #16B5D3;
    color: white;
    border: none;
}

hr {
    border-color: #2A405C;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown("""
<div class="hero">
    <div style="display:flex;justify-content:space-between;
                align-items:center;flex-wrap:wrap;gap:12px;">
        <div>
            <div class="hero-title">✈ AERO MONITOR</div>
            <div class="hero-subtitle">
                INTELLIGENT JET ENGINE FLEET MONITORING SYSTEM
            </div>
        </div>
        <div class="status-pill">● FLEET COMMAND CENTER</div>
    </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------
# LOAD FLEET PREDICTIONS
# --------------------------------------------------
@st.cache_data(ttl=60)
def load_fleet_predictions():

    data = pd.read_csv(
        DATA_PATH,
        sep=r"\s+",
        header=None
    )

    data = data.dropna(axis=1, how="all")

    data.columns = (
        ["unit_id", "cycle"]
        + [f"setting_{i}" for i in range(1, 4)]
        + [f"sensor_{i}" for i in range(1, 22)]
    )

    engine_ids = sorted(data["unit_id"].unique())
    results = []

    for engine_id in engine_ids:

        response = requests.get(
            f"{API_URL}/predict/test/{engine_id}",
            timeout=30
        )

        response.raise_for_status()

        result = response.json()
        prediction = result["prediction"]

        engine_rows = data[
            data["unit_id"] == engine_id
        ]

        results.append({
            "Engine ID": int(engine_id),
            "Recorded Cycles": int(
                engine_rows["cycle"].max()
            ),
            "Random Forest RUL": round(
                float(prediction["random_forest_rul"]), 2
            ),
            "LSTM RUL": round(
                float(prediction["lstm_rul"]), 2
            ),
            "Risk Level": prediction["risk_level"]
        })

    return pd.DataFrame(results)

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------
st.sidebar.markdown("## ✈ AERO MONITOR")
st.sidebar.caption("FLEET CONTROL PANEL")
st.sidebar.divider()

if st.sidebar.button(
    "🔄 Refresh Fleet Predictions",
    use_container_width=True
):
    load_fleet_predictions.clear()
    st.rerun()

if st.sidebar.button(
    "🩺 Check API Health",
    use_container_width=True
):
    try:
        health = requests.get(
            f"{API_URL}/health",
            timeout=5
        )

        if health.status_code == 200:
            st.sidebar.success("API Connected")
        else:
            st.sidebar.error("API Error")

    except requests.RequestException:
        st.sidebar.error("API Not Reachable")

st.sidebar.divider()

st.sidebar.markdown("### Dashboard Information")
st.sidebar.caption("Dataset: NASA C-MAPSS FD001")
st.sidebar.caption("Models: Random Forest + LSTM")
st.sidebar.caption("Backend: FastAPI")
st.sidebar.caption("Frontend: Streamlit")

st.sidebar.divider()

st.sidebar.caption(
    f"Last session: {datetime.now().strftime('%d %b %Y, %H:%M')}"
)

# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------
try:
    with st.spinner("Analyzing jet engine fleet..."):
        fleet_df = load_fleet_predictions()

except requests.RequestException:
    st.error(
        "Cannot connect to FastAPI. "
        "Please start the API server first."
    )
    st.stop()

except Exception as error:
    st.error(f"Error loading fleet data: {error}")
    st.stop()

if fleet_df.empty:
    st.warning("No engine predictions received.")
    st.stop()

# --------------------------------------------------
# FLEET METRICS
# --------------------------------------------------
total = len(fleet_df)

low = int(
    (fleet_df["Risk Level"] == "LOW").sum()
)

medium = int(
    (fleet_df["Risk Level"] == "MEDIUM").sum()
)

high = int(
    (fleet_df["Risk Level"] == "HIGH").sum()
)

st.markdown(
    '<div class="section-heading">📊 Fleet Overview</div>',
    unsafe_allow_html=True
)

c1, c2, c3, c4 = st.columns(4)

metrics = [
    (c1, "TOTAL ENGINES", total, "metric-card"),
    (c2, "LOW RISK", low, "metric-card metric-low"),
    (c3, "MEDIUM RISK", medium, "metric-card metric-medium"),
    (c4, "HIGH RISK", high, "metric-card metric-high")
]

for column, label, value, style in metrics:

    with column:
        st.markdown(
            f"""
            <div class="{style}">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.caption(
    f"Last updated: {datetime.now().strftime('%d-%m-%Y %H:%M:%S')}"
)

# --------------------------------------------------
# FLEET HEALTH DISTRIBUTION
# --------------------------------------------------
st.markdown(
    '<div class="section-heading">🌐 Fleet Health Analytics</div>',
    unsafe_allow_html=True
)

chart_col, health_col = st.columns([1.4, 1])

with chart_col:

    risk_df = pd.DataFrame({
        "Risk Level": ["LOW", "MEDIUM", "HIGH"],
        "Engines": [low, medium, high]
    })

    st.markdown(
        '<div class="info-card">',
        unsafe_allow_html=True
    )

    st.bar_chart(
        risk_df.set_index("Risk Level"),
        color="#12B8D8",
        height=280
    )

    st.markdown("</div>", unsafe_allow_html=True)

with health_col:

    st.markdown(
        '<div class="info-card">',
        unsafe_allow_html=True
    )

    st.markdown("### Fleet Health Status")

    if total:
        low_percent = low / total * 100
        medium_percent = medium / total * 100
        high_percent = high / total * 100

        st.markdown("**Low Risk**")
        st.progress(low_percent / 100)
        st.caption(f"{low_percent:.1f}% of fleet")

        st.markdown("**Medium Risk**")
        st.progress(medium_percent / 100)
        st.caption(f"{medium_percent:.1f}% of fleet")

        st.markdown("**High Risk**")
        st.progress(high_percent / 100)
        st.caption(f"{high_percent:.1f}% of fleet")

    st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------
# ENGINE FILTERING AND SEARCH
# --------------------------------------------------
st.markdown(
    '<div class="section-heading">🔍 Engine Intelligence Center</div>',
    unsafe_allow_html=True
)

filter_col, search_col = st.columns([1, 2])

with filter_col:
    selected_risk = st.selectbox(
        "Filter by Risk",
        ["ALL", "LOW", "MEDIUM", "HIGH"]
    )

with search_col:
    search_id = st.text_input(
        "Search Engine ID",
        placeholder="Enter engine number..."
    )

filtered_df = fleet_df.copy()

if selected_risk != "ALL":
    filtered_df = filtered_df[
        filtered_df["Risk Level"] == selected_risk
    ]

if search_id.strip():

    if search_id.strip().isdigit():
        filtered_df = filtered_df[
            filtered_df["Engine ID"]
            == int(search_id.strip())
        ]
    else:
        st.warning("Enter a valid numeric engine ID.")

st.caption(
    f"Showing {len(filtered_df)} of {total} engines"
)

st.dataframe(
    filtered_df.sort_values("Engine ID"),
    use_container_width=True,
    hide_index=True
)

# --------------------------------------------------
# MODEL COMPARISON
# --------------------------------------------------
st.markdown(
    '<div class="section-heading">🤖 AI Model Comparison</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="info-card">',
    unsafe_allow_html=True
)

st.line_chart(
    fleet_df.set_index("Engine ID")[
        ["Random Forest RUL", "LSTM RUL"]
    ],
    color=["#16C5E8", "#A78BFA"],
    height=350
)

st.markdown("</div>", unsafe_allow_html=True)

# --------------------------------------------------
# MAINTENANCE ALERTS
# --------------------------------------------------
st.markdown(
    '<div class="section-heading">🚨 Maintenance Alert Center</div>',
    unsafe_allow_html=True
)

high_risk_df = fleet_df[
    fleet_df["Risk Level"] == "HIGH"
].sort_values("LSTM RUL")

if high_risk_df.empty:

    st.markdown(
        """
        <div class="success-card">
            ✓ No high-risk engines detected.
            Continue routine monitoring.
        </div>
        """,
        unsafe_allow_html=True
    )

else:

    st.markdown(
        f"""
        <div class="alert-card">
            ⚠ <b>{len(high_risk_df)} HIGH-RISK ENGINES DETECTED</b>
            <br><br>
            These engines should be reviewed
            for maintenance planning.
        </div>
        """,
        unsafe_allow_html=True
    )

    st.dataframe(
        high_risk_df,
        use_container_width=True,
        hide_index=True
    )

# --------------------------------------------------
# DOWNLOAD REPORT
# --------------------------------------------------
st.markdown(
    '<div class="section-heading">📥 Fleet Reports</div>',
    unsafe_allow_html=True
)

csv_data = fleet_df.to_csv(
    index=False
).encode("utf-8")

st.download_button(
    label="Download Fleet Maintenance Report",
    data=csv_data,
    file_name="fleet_maintenance_report.csv",
    mime="text/csv",
    use_container_width=True
)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()

st.markdown(
    """
    <div style="text-align:center;color:#8199B5;padding:15px;">
        <b>AERO MONITOR</b> · NASA C-MAPSS FD001
        <br>
        Predictive Maintenance Intelligence System
        <br><br>
        <span style="font-size:11px;">
        Project risk thresholds are illustrative only,
        not certified aircraft maintenance limits.
        </span>
    </div>
    """,
    unsafe_allow_html=True
)