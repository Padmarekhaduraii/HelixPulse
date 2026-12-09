# HelixPulse — Hospital Treatment Estimation Portal

**HelixPulse** is an interactive clinical decision-support web application built with Python and Streamlit. Designed with a clean, sage-green editorial interface, it enables hospital staff and administrators to forecast patient treatment expenses, inpatient recovery duration, and post-discharge follow-up schedules using a multi-output regression pipeline.

---

## Key Features

- **Single-Patient Clinical Assessment:** Enter patient vitals and admission parameters (`Age`, `BMI`, `Blood_Pressure`, `Cholesterol`, `Hospital_Stay_Days`, and `Treatment_Intensity`) to immediately forecast estimated treatment costs, total recovery days, and recommended outpatient follow-up visits.
- **Care Tier Classification:** Automatically categorizes assessments into **Routine**, **Standard**, or **Intensive** care tiers based on treatment intensity levels.
- **Patient Estimates Ledger:** View, filter by care tier, search by case ID or age, sort by cost/recovery duration, and export historical session assessments as a `.csv` file.
- **Batch Patient Estimation:** Upload multi-patient `.csv` or `.xlsx` intake sheets to generate bulk predictions and download annotated results in one click.
- **Department Benchmarks:** Displays baseline hospital averages across treatment cost, recovery windows, and follow-up visits derived from reference clinical data.
- **Clean Frontend Separation:** All underlying modeling artifacts and training workflows remain encapsulated from the user-facing interface.

---

## Project Structure

```text
HelixPulse/
├── .streamlit/
│   └── config.toml                        # Custom sage & off-white UI theme configuration
├── .gitignore                             # Excludes virtual environments, caches, and checkpoints
├── 05_hospital_treatment_estimation.csv   # Reference hospital dataset (1,000 patient records)
├── app.py                                 # Main Streamlit frontend web application
├── hospital_model_Mul_linear.pkl          # Pre-trained multi-output Linear Regression model
├── README.md                              # Project documentation
└── requirements.txt                       # Python dependencies for local & cloud deployment
