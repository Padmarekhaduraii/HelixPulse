import io
import pickle
import textwrap
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression

# ==========================================================
# 1. PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="HelixPulse | Hospital Treatment Estimator",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).parent
MODEL_PATH = BASE_DIR / "hospital_model_Mul_linear.pkl"
DATASET_PATH = BASE_DIR / "05_hospital_treatment_estimation.csv"

FEATURE_COLS = [
    "Age",
    "BMI",
    "Blood_Pressure",
    "Cholesterol",
    "Hospital_Stay_Days",
    "Treatment_Intensity",
]
TARGET_COLS = ["Treatment_Cost", "Recovery_Days", "Followup_Visits"]


def render_html(html_str: str):
    st.markdown(textwrap.dedent(html_str).strip(), unsafe_allow_html=True)


# ==========================================================
# 2. SILENT MODEL LOADER (NO BACKEND EXPOSURE)
# ==========================================================

@st.cache_resource
def load_predictor():
    if MODEL_PATH.exists():
        with open(MODEL_PATH, "rb") as f:
            return pickle.load(f)

    if DATASET_PATH.exists():
        df = pd.read_csv(DATASET_PATH).dropna(subset=FEATURE_COLS + TARGET_COLS)
        model = LinearRegression()
        model.fit(df[FEATURE_COLS], df[TARGET_COLS])
        return model

    return None


predictor = load_predictor()


# ==========================================================
# 3. CUSTOM SAGE & EDITORIAL UI STYLING
# ==========================================================

render_html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

:root {
    --sage-bg: #7F9762;
    --canvas-bg: #F6F7F4;
    --sidebar-bg: #FFFFFF;
    --sage-soft: #DCE5CE;
    --sage-dark: #4E6337;
    --ink: #1E241B;
    --muted: #6C7568;
    --border: #E8ECE3;
}

.stApp {
    background-color: var(--canvas-bg);
    color: var(--ink);
    font-family: 'DM Sans', sans-serif;
}

#MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
    visibility: hidden;
    height: 0;
}

/* Force Left Sidebar to Stay Open & Visible */
[data-testid="stSidebar"] {
    background-color: var(--sidebar-bg) !important;
    border-right: 1px solid var(--border) !important;
    min-width: 255px !important;
    max-width: 255px !important;
    transform: none !important;
    visibility: visible !important;
}

[data-testid="stSidebarCollapseButton"],
[data-testid="collapsedControl"] {
    display: none !important;
}

.brand-header {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 4px 8px 24px 8px;
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 24px;
    font-weight: 700;
    color: var(--ink);
}

.brand-icon {
    width: 32px;
    height: 32px;
    border-radius: 8px;
    background: var(--sage-soft);
    color: var(--sage-dark);
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 16px;
}

div[role="radiogroup"] > label {
    background: transparent;
    border-radius: 12px;
    padding: 10px 14px !important;
    margin-bottom: 4px;
}

div[role="radiogroup"] > label:hover {
    background: #F3F5F0;
}

div[role="radiogroup"] > label:has(input:checked) {
    background: #F1F4EC !important;
    font-weight: 700 !important;
}

div[role="radiogroup"] label > div:first-child {
    display: none;
}

.page-header-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    margin-bottom: 18px;
}

.editorial-title {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 36px;
    font-weight: 700;
    color: var(--ink);
    margin: 0;
    line-height: 1.15;
}

.pill-group {
    display: flex;
    gap: 8px;
}

.filter-pill {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 7px 16px;
    font-size: 13px;
    font-weight: 500;
    color: var(--ink);
}

.filter-pill-sage {
    background: var(--sage-soft);
    border-color: var(--sage-soft);
    color: var(--sage-dark);
    font-weight: 600;
}

.kpi-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 16px;
    margin-bottom: 22px;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 20px 22px;
    box-shadow: 0 4px 14px rgba(30, 36, 27, 0.025);
}

.kpi-label {
    font-size: 12px;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin-bottom: 6px;
}

.kpi-value {
    font-family: 'Playfair Display', Georgia, serif !important;
    font-size: 30px;
    font-weight: 700;
    color: var(--ink);
}

.kpi-sub {
    font-size: 12px;
    color: var(--sage-dark);
    margin-top: 4px;
    font-weight: 500;
}

.row-header {
    display: grid;
    grid-template-columns: 1.1fr 1.2fr 1.1fr 1.1fr 1.3fr 1fr 1fr;
    padding: 8px 20px;
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
}

.floating-row {
    display: grid;
    grid-template-columns: 1.1fr 1.2fr 1.1fr 1.1fr 1.3fr 1fr 1fr;
    align-items: center;
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 15px 20px;
    margin-bottom: 10px;
    font-size: 14px;
    color: var(--ink);
    box-shadow: 0 2px 8px rgba(30, 36, 27, 0.02);
}

.row-id { font-weight: 700; }

.row-badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 600;
    background: var(--sage-soft);
    color: var(--sage-dark);
}

[data-testid="stForm"] {
    background: #FFFFFF;
    border: 1px solid var(--border);
    border-radius: 18px;
    padding: 26px;
    box-shadow: 0 4px 16px rgba(30, 36, 27, 0.03);
}

[data-testid="stFormSubmitButton"] button,
.stButton > button,
.stDownloadButton > button {
    background-color: #7F9762 !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 999px !important;
    padding: 0.65rem 1.8rem !important;
    font-weight: 600 !important;
    font-size: 14px !important;
}

[data-testid="stFormSubmitButton"] button:hover,
.stButton > button:hover,
.stDownloadButton > button:hover {
    background-color: #4E6337 !important;
    color: #FFFFFF !important;
}
</style>
""")


# ==========================================================
# 4. SESSION STATE INITIALIZATION
# ==========================================================

if "assessments" not in st.session_state:
    st.session_state.assessments = []

if "latest_result" not in st.session_state:
    st.session_state.latest_result = None


def classify_care_tier(intensity: int) -> str:
    if intensity >= 7:
        return "Intensive"
    if intensity >= 4:
        return "Standard"
    return "Routine"


# ==========================================================
# 5. LEFT NAVIGATION SIDEBAR (ALWAYS EXPANDED)
# ==========================================================

with st.sidebar:
    render_html("""
    <div class="brand-header">
        <span class="brand-icon">🌿</span>
        <span>HelixPulse</span>
    </div>
    """)

    nav_choice = st.radio(
        "Navigation",
        options=[
            "📋  New Assessment",
            "🗂️  Patient Estimates",
            "📑  Batch Upload",
            "📊  Care Overview",
            "❓  Help Guide",
        ],
        label_visibility="collapsed",
    )

    st.markdown("<div style='height: 180px;'></div>", unsafe_allow_html=True)
    render_html("""
    <div style="padding: 12px 14px; border-top: 1px solid #E8ECE3; font-size: 13px; color: #6C7568;">
        <div style="font-weight: 600; color: #1E241B;">HelixPulse Portal</div>
        <div>Outpatient & Inpatient Desk</div>
    </div>
    """)


# ==========================================================
# 6. TOP SEARCH BAR
# ==========================================================

search_query = st.text_input(
    "Search",
    placeholder="Search patient assessment ID, care tier, or age...",
    label_visibility="collapsed",
)


# ==========================================================
# 7. PAGE VIEWS
# ==========================================================

if nav_choice == "📋  New Assessment":
    render_html("""
    <div class="page-header-row">
        <h1 class="editorial-title">Treatment Estimation</h1>
        <div class="pill-group">
            <span class="filter-pill filter-pill-sage">HelixPulse Clinical</span>
            <span class="filter-pill">Instant Forecast</span>
        </div>
    </div>
    """)

    if predictor is None:
        st.warning("Service is temporarily unavailable. Please ensure the estimation package is configured.")
    else:
        with st.form("patient_intake_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Patient Age (Years)", min_value=1, max_value=110, value=50, step=1)
                cholesterol = st.number_input("Cholesterol (mg/dL)", min_value=80.0, max_value=450.0, value=210.0, step=1.0)
            with c2:
                bmi = st.number_input("Body Mass Index (BMI)", min_value=10.0, max_value=60.0, value=26.5, step=0.1, format="%.1f")
                stay_days = st.number_input("Expected Hospital Stay (Days)", min_value=1, max_value=60, value=3, step=1)
            with c3:
                bp = st.number_input("Blood Pressure (Systolic mmHg)", min_value=70.0, max_value=240.0, value=130.0, step=1.0)
                intensity = st.slider("Treatment Intensity Level (1 – 10)", min_value=1, max_value=10, value=5)

            submitted = st.form_submit_button("Calculate Treatment Estimate")

        if submitted:
            input_df = pd.DataFrame([{
                "Age": age,
                "BMI": bmi,
                "Blood_Pressure": bp,
                "Cholesterol": cholesterol,
                "Hospital_Stay_Days": stay_days,
                "Treatment_Intensity": intensity,
            }])

            pred = np.asarray(predictor.predict(input_df)).reshape(-1)
            est_cost = max(0.0, float(pred[0]))
            est_recovery = max(1.0, float(pred[1]))
            est_followups = max(1, int(round(float(pred[2]))))

            record_id = f"{100000 + len(st.session_state.assessments) + 1}"
            record = {
                "ID": record_id,
                "Date": datetime.now().strftime("%m/%d/%Y %H:%M"),
                "Age": age,
                "BMI": bmi,
                "BP": int(bp),
                "Cholesterol": int(cholesterol),
                "Stay_Days": stay_days,
                "Intensity": intensity,
                "Care_Tier": classify_care_tier(intensity),
                "Treatment_Cost": est_cost,
                "Recovery_Days": est_recovery,
                "Followup_Visits": est_followups,
            }

            st.session_state.latest_result = record
            st.session_state.assessments.insert(0, record)

        if st.session_state.latest_result is not None:
            res = st.session_state.latest_result
            render_html(f"""
            <div style="margin-top: 22px;">
                <div class="kpi-grid">
                    <div class="kpi-card">
                        <div class="kpi-label">Estimated Treatment Cost</div>
                        <div class="kpi-value">₹{res['Treatment_Cost']:,.2f}</div>
                        <div class="kpi-sub">Case #{res['ID']} · {res['Care_Tier']} Care</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Expected Recovery Duration</div>
                        <div class="kpi-value">{res['Recovery_Days']:.1f} Days</div>
                        <div class="kpi-sub">Includes {res['Stay_Days']} inpatient day(s)</div>
                    </div>
                    <div class="kpi-card">
                        <div class="kpi-label">Recommended Follow-Ups</div>
                        <div class="kpi-value">{res['Followup_Visits']} Visits</div>
                        <div class="kpi-sub">Post-discharge outpatient schedule</div>
                    </div>
                </div>
            </div>
            """)

elif nav_choice == "🗂️  Patient Estimates":
    col_title, col_f1, col_f2 = st.columns([3, 1.2, 1.2])
    with col_title:
        render_html('<h1 class="editorial-title">Patient Estimates</h1>')
    with col_f1:
        tier_filter = st.selectbox("Care Tier", ["All Tiers", "Routine", "Standard", "Intensive"], label_visibility="collapsed")
    with col_f2:
        sort_filter = st.selectbox("Sort By", ["Newest First", "Highest Cost", "Longest Recovery"], label_visibility="collapsed")

    records = list(st.session_state.assessments)

    if tier_filter != "All Tiers":
        records = [r for r in records if r["Care_Tier"] == tier_filter]

    if search_query.strip():
        q = search_query.strip().lower()
        records = [
            r for r in records
            if q in r["ID"].lower() or q in r["Care_Tier"].lower() or q in str(r["Age"])
        ]

    if sort_filter == "Highest Cost":
        records.sort(key=lambda x: x["Treatment_Cost"], reverse=True)
    elif sort_filter == "Longest Recovery":
        records.sort(key=lambda x: x["Recovery_Days"], reverse=True)

    if not records:
        st.info("No patient assessments recorded yet. Use **New Assessment** to generate an estimate.")
    else:
        render_html("""
        <div class="row-header">
            <div># Case ID</div>
            <div>Date & Time</div>
            <div>Care Tier</div>
            <div>Patient Profile</div>
            <div>Estimated Cost</div>
            <div>Recovery</div>
            <div>Follow-Ups</div>
        </div>
        """)

        for r in records[:10]:
            render_html(f"""
            <div class="floating-row">
                <div class="row-id">{r['ID']}</div>
                <div style="color:#6C7568; font-size:13px;">{r['Date']}</div>
                <div><span class="row-badge">{r['Care_Tier']}</span></div>
                <div>Age {r['Age']} · BMI {r['BMI']}</div>
                <div style="font-weight:700;">₹{r['Treatment_Cost']:,.2f}</div>
                <div>{r['Recovery_Days']:.1f} days</div>
                <div>{r['Followup_Visits']} visits</div>
            </div>
            """)

        export_df = pd.DataFrame(records)
        st.download_button(
            "Export Records (.csv)",
            data=export_df.to_csv(index=False),
            file_name="HelixPulse_Patient_Estimates.csv",
            mime="text/csv",
        )

elif nav_choice == "📑  Batch Upload":
    render_html("""
    <div class="page-header-row">
        <h1 class="editorial-title">Batch Patient Estimation</h1>
        <div class="pill-group">
            <span class="filter-pill filter-pill-sage">CSV & Excel Supported</span>
        </div>
    </div>
    """)

    st.write("Upload a patient intake sheet containing **Age, BMI, Blood_Pressure, Cholesterol, Hospital_Stay_Days, and Treatment_Intensity**.")

    batch_file = st.file_uploader("Upload Patient File", type=["csv", "xlsx"], label_visibility="collapsed")

    if batch_file is not None and predictor is not None:
        df_batch = pd.read_csv(batch_file) if batch_file.name.endswith(".csv") else pd.read_excel(batch_file)
        missing = [c for c in FEATURE_COLS if c not in df_batch.columns]

        if missing:
            st.error(f"Missing required patient columns: {', '.join(missing)}")
        else:
            preds = np.asarray(predictor.predict(df_batch[FEATURE_COLS]))
            result_df = df_batch.copy()
            result_df["Estimated_Cost"] = np.round(np.maximum(0, preds[:, 0]), 2)
            result_df["Estimated_Recovery_Days"] = np.round(np.maximum(1, preds[:, 1]), 1)
            result_df["Recommended_Followups"] = np.maximum(1, np.round(preds[:, 2]).astype(int))

            st.dataframe(result_df.head(20), use_container_width=True)
            st.download_button(
                "Download Estimated Sheet (.csv)",
                data=result_df.to_csv(index=False),
                file_name="HelixPulse_Batch_Estimates.csv",
                mime="text/csv",
            )

elif nav_choice == "📊  Care Overview":
    render_html("""
    <div class="page-header-row">
        <h1 class="editorial-title">Department Benchmarks</h1>
        <div class="pill-group">
            <span class="filter-pill filter-pill-sage">Hospital Reference Norms</span>
        </div>
    </div>
    """)

    if DATASET_PATH.exists():
        ref_df = pd.read_csv(DATASET_PATH)
        avg_cost = ref_df["Treatment_Cost"].mean()
        avg_rec = ref_df["Recovery_Days"].mean()
        avg_vis = ref_df["Followup_Visits"].mean()

        render_html(f"""
        <div class="kpi-grid">
            <div class="kpi-card">
                <div class="kpi-label">Average Treatment Cost</div>
                <div class="kpi-value">₹{avg_cost:,.2f}</div>
                <div class="kpi-sub">Across {len(ref_df):,} hospital cases</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Average Recovery Window</div>
                <div class="kpi-value">{avg_rec:.1f} Days</div>
                <div class="kpi-sub">Standard inpatient discharge baseline</div>
            </div>
            <div class="kpi-card">
                <div class="kpi-label">Average Follow-Up Care</div>
                <div class="kpi-value">{avg_vis:.1f} Visits</div>
                <div class="kpi-sub">Recommended post-treatment checkups</div>
            </div>
        </div>
        """)
    else:
        st.info("Reference benchmark records are not loaded.")

elif nav_choice == "❓  Help Guide":
    render_html("""
    <div class="page-header-row">
        <h1 class="editorial-title">Clinical Guide</h1>
    </div>
    <div class="kpi-card">
        <div class="kpi-label">How to Use HelixPulse</div>
        <p style="margin-top: 8px; line-height: 1.6; color: #1E241B;">
            1. Open <b>New Assessment</b> from the left menu and enter the patient's vitals, expected stay duration, and treatment intensity.<br>
            2. Click <b>Calculate Treatment Estimate</b> to view projected treatment costs, recovery days, and follow-up visits.<br>
            3. Review or export previous calculations anytime under <b>Patient Estimates</b>, or process multiple patients at once in <b>Batch Upload</b>.
        </p>
    </div>
    """)