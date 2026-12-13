BIT34503 TB EARLY WARNING DASHBOARD
Single-page Streamlit application

CONTENTS
- app.py: dashboard application
- requirements.txt: Python dependencies for Streamlit Community Cloud
- .streamlit/config.toml: light theme and high-contrast default colours
- TB_Population_Merged_Audited_2016_2025.csv: historical TB incidence and population-density dataset
- TB_Prescriptive_Risk_Alerts_2022_2024.csv: retrospective held-out risk predictions
- hh_lq_state.csv: household and living-quarters dataset used to derive estimated average household size

DEPLOY TO STREAMLIT COMMUNITY CLOUD
1. Extract this ZIP file.
2. Upload all files and the .streamlit folder to the ROOT of your GitHub repository.
3. Commit the changes to the main branch.
4. In Streamlit Community Cloud, create or edit the app using:
   Repository: your GitHub repository
   Branch: main
   Main file path: app.py
5. Deploy. Streamlit installs the packages listed in requirements.txt.

DASHBOARD CONTENTS - ONE PAGE
- Executive KPI cards
- Three interactive controls: geographical area, historical year range, risk alert sensitivity threshold
- Descriptive analytics: five-number summary, mean, median, IQR, standard deviation, longitudinal fever chart and visible warning reference
- Diagnostic analytics: Pearson correlation heatmap, multivariate scatter matrix, OLS scatter plots and lagged-feature correlation
- Predictive analytics: Logistic Regression held-out test metrics, confusion matrix and ROC curve / ROC-AUC
- Prescriptive analytics: dynamic risk gauge, project-defined risk bands, alert banner, action protocols, risk distribution and assessment table

DATA AND INTERPRETATION LIMITATIONS
- The included historical dataset has 143 state-year records across 15 geographical units, 2016-2025. Coverage is unbalanced.
- TB new-case counts are supplied for 2025 only in the included historical dataset. Other years are represented by incidence rates.
- Density for 2016-2020 is calculated using DOSM population and 2025 land area; published density is identified in the source-method field for 2021-2025.
- Average household size is estimated as population divided by households for matched state-years. It is not a direct overcrowding measure.
- The 42 predictive records are retrospective held-out test results for 2022-2024, not future or live forecasts.
- Green (<0.50), Amber (0.50 to <0.75) and Red (>=0.75) are project-defined probability bands, not official KKM thresholds.
- The warning line is a statistical reference calculated from selected annual mean incidence values (mean + 2 standard deviations), not an official KKM epidemic threshold.
- Correlation and OLS results are exploratory and do not establish causation.
- The dashboard is an academic prototype, not a clinical tool or official KKM surveillance system.

IMPORTANT
Keep app.py, requirements.txt, the .streamlit folder and all three CSV files in the repository root (the .streamlit folder itself must remain a folder). Do not rename app.py.
