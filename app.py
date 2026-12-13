from pathlib import Path
import html
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

warnings.filterwarnings("ignore", category=FutureWarning)
BASE = Path(__file__).parent
TB_FILE = BASE / "TB_Population_Merged_Audited_2016_2025.csv"
RISK_FILE = BASE / "TB_Prescriptive_Risk_Alerts_2022_2024.csv"
HH_FILE = BASE / "hh_lq_state.csv"

st.set_page_config(
    page_title="TB Early Warning Dashboard | Malaysia",
    page_icon="\U0001FAC1",
    layout="wide",
    initial_sidebar_state="expanded",
)

# High-contrast blue, white and purple theme.
NAVY = "#172554"
BLUE = "#2563EB"
PURPLE = "#6D5CE8"
PURPLE_DARK = "#5637B8"
INK = "#172033"
MUTED = "#475569"
BORDER = "#D8E0EE"
BG = "#F6F8FC"
WHITE = "#FFFFFF"
GREEN = "#15803D"
AMBER = "#B45309"
RED = "#B91C1C"

st.markdown(
    f"""
    <style>
    :root {{
      --primary: {PURPLE};
      --text: {INK};
      --background-color: {BG};
      --secondary-background-color: {WHITE};
    }}
    html, body, [data-testid="stAppViewContainer"] {{
      background: {BG} !important;
      color: {INK} !important;
      font-family: Arial, Helvetica, sans-serif !important;
    }}
    .block-container {{
      max-width: 1600px !important;
      padding: 1.15rem 1.55rem 2.2rem !important;
    }}
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] span,
    [data-testid="stCaptionContainer"],
    [data-testid="stCaptionContainer"] p,
    label {{ color: {INK} !important; }}
    [data-testid="stMarkdownContainer"] p {{
      font-size: 16px !important;
      line-height: 1.55 !important;
    }}
    [data-testid="stCaptionContainer"] p {{
      color: {MUTED} !important;
      font-size: 14px !important;
      line-height: 1.5 !important;
    }}
    h1, h2, h3, h4, h5 {{ color: {NAVY} !important; font-weight: 800 !important; }}
    h1 {{ font-size: 2rem !important; }}
    h2 {{ font-size: 1.55rem !important; }}
    h3 {{ font-size: 1.22rem !important; }}
    [data-testid="stSidebar"] {{
      background: {NAVY} !important;
      border-right: 1px solid #2D3F70;
    }}
    [data-testid="stSidebar"] * {{ color: #FFFFFF !important; }}
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-baseweb="tag"] * {{ color: {INK} !important; }}
    [data-testid="stSidebar"] input {{ color: {INK} !important; }}
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {{ color: #E2E8F0 !important; }}
    [data-testid="stSidebar"] label {{ font-size: 15px !important; font-weight: 700 !important; }}
    .hero {{
      background: linear-gradient(110deg, {NAVY} 0%, #243B79 62%, {PURPLE_DARK} 100%);
      border-radius: 16px; padding: 25px 28px; margin-bottom: 18px;
      border: 1px solid #30457C; box-shadow: 0 7px 22px rgba(23,37,84,.12);
    }}
    .hero-eyebrow {{ color: #DCE5FF !important; font-size: 13px !important; font-weight: 800 !important; letter-spacing: 1px; }}
    .hero-title {{ color: #FFFFFF !important; font-size: 31px !important; line-height: 1.2 !important; font-weight: 800 !important; margin: 8px 0 7px !important; }}
    .hero-subtitle {{ color: #F1F5FF !important; font-size: 16px !important; line-height: 1.5 !important; margin: 0 !important; }}
    .hero-meta {{ color: #E0E7FF !important; font-size: 13px !important; font-weight: 700 !important; margin-top: 12px !important; }}
    .section-heading {{
      margin: 25px 0 5px; padding: 10px 14px;
      border-left: 6px solid {PURPLE}; border-radius: 7px;
      background: #E9EDFF; color: {NAVY} !important;
      font-size: 22px !important; font-weight: 800 !important; line-height: 1.3 !important;
    }}
    .section-description {{ color: {MUTED} !important; font-size: 15px !important; line-height: 1.55 !important; margin: 4px 0 13px 2px !important; }}
    .kpi-card {{
      background: {WHITE}; border: 1px solid {BORDER}; border-top: 4px solid {BLUE};
      border-radius: 12px; padding: 15px 16px; min-height: 118px;
      box-shadow: 0 2px 8px rgba(23,37,84,.045);
    }}
    .kpi-label {{ color: {MUTED} !important; font-size: 14px !important; font-weight: 800 !important; line-height: 1.35 !important; letter-spacing: .15px; }}
    .kpi-value {{ color: {NAVY} !important; font-size: 27px !important; font-weight: 800 !important; line-height: 1.25 !important; margin-top: 9px !important; overflow-wrap: anywhere; }}
    .kpi-hint {{ color: {MUTED} !important; font-size: 13px !important; line-height: 1.4 !important; margin-top: 6px !important; }}
    .panel-title {{ color: {NAVY} !important; font-size: 17px !important; font-weight: 800 !important; margin: 2px 0 8px !important; }}
    .info-box {{ background: #EEF3FF; border: 1px solid #CCD8FA; border-left: 4px solid {BLUE}; border-radius: 8px; padding: 12px 14px; color: #243B79 !important; font-size: 14px !important; line-height: 1.55 !important; margin: 8px 0 12px; }}
    .alert-box {{ border-radius: 10px; padding: 15px 17px; border: 1px solid; font-size: 15px !important; line-height: 1.55 !important; }}
    .alert-low {{ background: #F0FDF4; border-color: #86EFAC; color: #14532D !important; }}
    .alert-mid {{ background: #FFFBEB; border-color: #FCD34D; color: #78350F !important; }}
    .alert-high {{ background: #FEF2F2; border-color: #FCA5A5; color: #7F1D1D !important; }}
    .footer-note {{ background: #E9EDFF; border: 1px solid #CCD8FA; border-radius: 8px; padding: 11px 14px; color: {NAVY} !important; font-size: 13px !important; line-height: 1.5 !important; margin-top: 18px; }}
    div[data-testid="stMetric"] {{ background: #FFFFFF !important; border: 1px solid {BORDER} !important; border-radius: 10px !important; padding: 12px 14px !important; }}
    div[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-size: 15px !important; font-weight: 800 !important; }}
    div[data-testid="stMetricValue"] {{ color: {NAVY} !important; font-size: 26px !important; font-weight: 800 !important; }}
    [data-testid="stDataFrame"] {{ border: 1px solid {BORDER}; border-radius: 9px; }}
    div.stButton > button, div.stDownloadButton > button {{
      background: {BLUE} !important; color: #FFFFFF !important; border: 1px solid {BLUE} !important;
      border-radius: 8px !important; font-size: 15px !important; font-weight: 700 !important;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{ background: {NAVY} !important; color: #FFFFFF !important; }}
    [data-testid="stExpander"] summary p {{ color: {NAVY} !important; font-size: 15px !important; font-weight: 700 !important; }}
    hr {{ border-color: {BORDER} !important; }}
    footer, #MainMenu {{ visibility: hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading the included project datasets...")
def load_data():
    required_tb = {"State", "Year", "TB_incidence_per_100k", "Population_density_persons_per_km2", "Population_thousand", "TB_new_cases"}
    required_risk = {"State", "Year", "Actual_Risk", "Predicted_Risk", "Risk_Probability", "Risk_Level", "Recommended_Action"}
    tb = pd.read_csv(TB_FILE)
    risk = pd.read_csv(RISK_FILE)
    hh = pd.read_csv(HH_FILE)
    missing_tb = required_tb - set(tb.columns)
    missing_risk = required_risk - set(risk.columns)
    if missing_tb:
        raise ValueError(f"Historical dataset is missing columns: {sorted(missing_tb)}")
    if missing_risk:
        raise ValueError(f"Risk dataset is missing columns: {sorted(missing_risk)}")

    tb["Year"] = pd.to_numeric(tb["Year"], errors="coerce")
    for col in ["TB_incidence_per_100k", "TB_new_cases", "Population_thousand", "Population_density_persons_per_km2"]:
        tb[col] = pd.to_numeric(tb[col], errors="coerce")
    tb = tb.dropna(subset=["State", "Year", "TB_incidence_per_100k"]).copy()
    tb["Year"] = tb["Year"].astype(int)

    risk["Year"] = pd.to_numeric(risk["Year"], errors="coerce")
    for col in ["Risk_Probability", "Actual_Risk", "Predicted_Risk"]:
        risk[col] = pd.to_numeric(risk[col], errors="coerce")
    risk = risk.dropna(subset=["State", "Year", "Risk_Probability", "Actual_Risk", "Predicted_Risk"]).copy()
    risk["Year"] = risk["Year"].astype(int)
    risk["Actual_Risk"] = risk["Actual_Risk"].astype(int)
    risk["Predicted_Risk"] = risk["Predicted_Risk"].astype(int)
    risk["Risk_Probability"] = risk["Risk_Probability"].clip(0, 1)

    # Calculate estimated persons per household only where state-year population is available.
    hh["year"] = pd.to_datetime(hh["date"], errors="coerce").dt.year
    hh["households"] = pd.to_numeric(hh["households"], errors="coerce")
    population = tb[["State", "Year", "Population_thousand"]].drop_duplicates()
    population = population.rename(columns={"State": "state", "Year": "year"})
    hh_joined = hh.merge(population, on=["state", "year"], how="inner")
    hh_joined["Average_Household_Size"] = (hh_joined["Population_thousand"] * 1000 / hh_joined["households"])
    tb = tb.merge(
        hh_joined[["state", "year", "Average_Household_Size"]],
        left_on=["State", "Year"], right_on=["state", "year"], how="left", validate="one_to_one"
    ).drop(columns=["state", "year"])
    return tb, risk, hh_joined


try:
    tb, risk, hh_joined = load_data()
except Exception as exc:
    st.error(f"Unable to load the dashboard datasets: {exc}")
    st.stop()

# Sidebar controls: three real controls, all used by the charts and alerts.
with st.sidebar:
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:10px;margin-bottom:6px;">
          <div style="background:linear-gradient(135deg,{BLUE},{PURPLE});border-radius:10px;padding:9px 11px;color:#fff !important;font-size:18px;font-weight:800;">TB</div>
          <div><div style="color:#FFFFFF !important;font-size:16px;font-weight:800;">PUBLIC HEALTH</div>
          <div style="color:#DCE5FF !important;font-size:12px;font-weight:700;letter-spacing:.8px;">MALAYSIA · SDG 3</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.markdown("### Dashboard filters")
    states = sorted(tb["State"].dropna().unique().tolist())
    selected_states = st.multiselect(
        "State / geographical area",
        options=states,
        default=states,
        help="Select one or more states or federal territories. All analytical sections update when changed.",
    )
    min_year, max_year = int(tb["Year"].min()), int(tb["Year"].max())
    selected_years = st.slider(
        "Historical year range",
        min_value=min_year,
        max_value=max_year,
        value=(min_year, max_year),
        step=1,
    )
    alert_threshold = st.slider(
        "Risk alert sensitivity threshold",
        min_value=0.50,
        max_value=0.95,
        value=0.75,
        step=0.05,
        format="%.2f",
        help="Controls the percentage of retrospective test records counted as alerts. This is a project setting, not an official KKM threshold.",
    )
    st.markdown("---")
    st.caption("All filters update the relevant charts, summary cards, model evaluation and risk assessment.")

filtered = tb[
    tb["State"].isin(selected_states)
    & tb["Year"].between(selected_years[0], selected_years[1])
].copy()
risk_filtered = risk[
    risk["State"].isin(selected_states)
    & risk["Year"].between(max(2022, selected_years[0]), min(2024, selected_years[1]))
].copy()

# Header: single page, no secondary pages or unrelated sections.
st.markdown(
    f"""
    <div class="hero">
      <div class="hero-eyebrow">BIT34503 DATA SCIENCE PROJECT · UNITED NATIONS SDG 3</div>
      <div class="hero-title">TB EARLY WARNING &amp; PREDICTIVE ANALYTICS SYSTEM – MALAYSIA</div>
      <p class="hero-subtitle">A single-page academic decision-support dashboard for tuberculosis surveillance, diagnostic analysis, predictive risk assessment and prescriptive response.</p>
      <div class="hero-meta">GOOD HEALTH AND WELL-BEING &nbsp; | &nbsp; HISTORICAL COVERAGE: 2016–2025 &nbsp; | &nbsp; STATE-LEVEL ANALYSIS</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def section(title, description):
    st.markdown(f'<div class="section-heading">{html.escape(title)}</div>', unsafe_allow_html=True)
    st.markdown(f'<div class="section-description">{html.escape(description)}</div>', unsafe_allow_html=True)


def kpi(label, value, hint, accent):
    st.markdown(
        f'<div class="kpi-card" style="border-top-color:{accent};">'
        f'<div class="kpi-label">{html.escape(str(label))}</div>'
        f'<div class="kpi-value">{html.escape(str(value))}</div>'
        f'<div class="kpi-hint">{html.escape(str(hint))}</div></div>',
        unsafe_allow_html=True,
    )


def style_fig(fig, height=360, title=None):
    fig.update_layout(
        height=height,
        title=dict(text=title, font=dict(size=19, color=NAVY, family="Arial")) if title else None,
        paper_bgcolor=WHITE,
        plot_bgcolor=WHITE,
        font=dict(family="Arial, sans-serif", size=14, color=INK),
        margin=dict(l=58, r=28, t=58, b=58),
        hoverlabel=dict(bgcolor=NAVY, font_color=WHITE, font_size=14),
        legend=dict(font=dict(size=13, color=INK)),
    )
    fig.update_xaxes(
        title_font=dict(size=15, color=NAVY),
        tickfont=dict(size=13, color=INK),
        gridcolor="#E8EDF5", zerolinecolor=BORDER,
    )
    fig.update_yaxes(
        title_font=dict(size=15, color=NAVY),
        tickfont=dict(size=13, color=INK),
        gridcolor="#E8EDF5", zerolinecolor=BORDER,
    )
    return fig


# Executive KPI row: honest labels reflect the source data and retrospective nature of predictions.
latest_year = int(filtered["Year"].max()) if not filtered.empty else max_year
latest_rows = filtered[filtered["Year"] == latest_year] if not filtered.empty else filtered
if not filtered.empty:
    historical_baseline = float(filtered["TB_incidence_per_100k"].mean())
    latest_incidence = float(latest_rows["TB_incidence_per_100k"].mean())
else:
    historical_baseline = np.nan
    latest_incidence = np.nan

if latest_year == 2025 and not latest_rows.empty and latest_rows["TB_new_cases"].notna().any():
    latest_cases = latest_rows["TB_new_cases"].sum(min_count=1)
    case_value = f"{latest_cases:,.0f}"
    case_hint = "Reported new TB cases in 2025 for selected areas"
else:
    case_value = "Not available"
    case_hint = "Included source provides state case counts for 2025 only"

if not risk_filtered.empty:
    alert_share = float((risk_filtered["Risk_Probability"] >= alert_threshold).mean() * 100)
    alert_value = f"{alert_share:.1f}%"
    alert_hint = f"{int((risk_filtered['Risk_Probability'] >= alert_threshold).sum())} of {len(risk_filtered)} retrospective test records at or above {alert_threshold:.2f}"
else:
    alert_value = "N/A"
    alert_hint = "No 2022–2024 test records in current filters"

c1, c2, c3, c4 = st.columns(4, gap="medium")
with c1:
    kpi("Active region / selected areas", f"{len(selected_states)} of {len(states)}", "Selected Malaysian states and federal territories", BLUE)
with c2:
    kpi(f"Reported TB case volume · {latest_year}", case_value, case_hint, PURPLE)
with c3:
    kpi("Historical incidence baseline", f"{historical_baseline:.1f}" if pd.notna(historical_baseline) else "N/A", "Mean TB incidence per 100,000 across selected records", BLUE)
with c4:
    kpi("Retrospective risk alert share", alert_value, alert_hint, PURPLE)

# -----------------------------------------------------------------------------
# 01 DESCRIPTIVE ANALYTICS
# -----------------------------------------------------------------------------
section(
    "01 | DESCRIPTIVE ANALYTICS — What happened?",
    "Historical TB baseline, five-number summary, central tendency, dispersion and longitudinal incidence compared with a visible statistical warning reference.",
)
incidence = pd.to_numeric(filtered["TB_incidence_per_100k"], errors="coerce").dropna()
if not incidence.empty:
    q1, median, q3 = incidence.quantile([0.25, 0.50, 0.75])
    stats_rows = [
        ("Minimum", incidence.min()),
        ("Q1 (25th percentile)", q1),
        ("Median", median),
        ("Q3 (75th percentile)", q3),
        ("Maximum", incidence.max()),
        ("Mean", incidence.mean()),
        ("Standard deviation", incidence.std(ddof=1)),
        ("Interquartile range (IQR)", q3 - q1),
    ]
    left_stats, right_chart = st.columns([0.92, 2.08], gap="large")
    with left_stats:
        st.markdown('<div class="panel-title">TB incidence distribution summary</div>', unsafe_allow_html=True)
        for start in [0, 4]:
            cols = st.columns(2, gap="small")
            for col, (label, value) in zip(cols, stats_rows[start:start + 2]):
                with col:
                    st.metric(label, f"{value:.1f}" if pd.notna(value) else "N/A")
        st.markdown(
            '<div class="info-box">All summary values are calculated from the selected state-year TB incidence observations and expressed per 100,000 population.</div>',
            unsafe_allow_html=True,
        )
    with right_chart:
        annual = filtered.groupby("Year", as_index=False)["TB_incidence_per_100k"].mean().sort_values("Year")
        annual_mean = float(annual["TB_incidence_per_100k"].mean())
        annual_sd = float(annual["TB_incidence_per_100k"].std(ddof=1)) if len(annual) > 1 else 0.0
        warning_reference = annual_mean + 2 * annual_sd
        fever = go.Figure()
        fever.add_trace(go.Scatter(
            x=annual["Year"], y=annual["TB_incidence_per_100k"],
            mode="lines+markers+text", name="Observed annual mean",
            text=annual["TB_incidence_per_100k"].round(1), textposition="top center",
            line=dict(color=BLUE, width=3.5), marker=dict(color=PURPLE, size=8),
            hovertemplate="Year: %{x}<br>Mean incidence: %{y:.1f} per 100,000<extra></extra>",
        ))
        fever.add_hline(y=annual_mean, line_dash="dot", line_color=PURPLE, line_width=2,
                        annotation_text=f"Historical mean: {annual_mean:.1f}", annotation_position="bottom right",
                        annotation_font=dict(color=PURPLE, size=12))
        fever.add_hline(y=warning_reference, line_dash="dash", line_color=RED, line_width=2,
                        annotation_text=f"Warning reference: {warning_reference:.1f}", annotation_position="top left",
                        annotation_font=dict(color=RED, size=12))
        fever.update_layout(title="Longitudinal fever chart | Annual mean TB incidence",
                            xaxis_title="Year", yaxis_title="TB incidence per 100,000", showlegend=False)
        fever.update_xaxes(dtick=1)
        st.plotly_chart(style_fig(fever, 420), use_container_width=True, config={"displayModeBar": False})
        st.caption("Warning reference = mean of selected annual state means + 2 standard deviations. It is an analytical reference, not an official KKM outbreak threshold.")

    state_year = latest_rows.sort_values("TB_incidence_per_100k", ascending=True)
    state_fig = px.bar(
        state_year, x="TB_incidence_per_100k", y="State", orientation="h",
        text="TB_incidence_per_100k", color_discrete_sequence=[PURPLE],
        labels={"TB_incidence_per_100k": "TB incidence per 100,000", "State": "State"},
    )
    state_fig.update_traces(texttemplate="%{text:.1f}", textposition="outside", cliponaxis=False)
    state_fig.update_layout(title=f"State comparison | {latest_year}", yaxis_title="", xaxis_title="TB incidence per 100,000")
    st.plotly_chart(style_fig(state_fig, max(360, 26 * len(state_year) + 110)), use_container_width=True, config={"displayModeBar": False})
else:
    st.warning("No TB incidence records match the selected state and year filters.")

# -----------------------------------------------------------------------------
# 02 DIAGNOSTIC ANALYTICS
# -----------------------------------------------------------------------------
section(
    "02 | DIAGNOSTIC ANALYTICS — Why did it happen?",
    "Explore bivariate and multivariate associations using correlation heatmaps, scatter plots with OLS trendlines and lagged TB features. Associations are exploratory and do not establish causation.",
)
lag_source = tb[["State", "Year", "TB_incidence_per_100k"]].copy().sort_values(["State", "Year"])
lag_group = lag_source.groupby("State", sort=False)
lag_source["TB_lag1"] = lag_group["TB_incidence_per_100k"].shift(1)
lag_source["TB_lag2"] = lag_group["TB_incidence_per_100k"].shift(2)
lag_source["Year_lag1"] = lag_group["Year"].shift(1)
lag_source["Year_lag2"] = lag_group["Year"].shift(2)
lag_source.loc[(lag_source["Year"] - lag_source["Year_lag1"]) != 1, "TB_lag1"] = np.nan
lag_source.loc[(lag_source["Year"] - lag_source["Year_lag2"]) != 2, "TB_lag2"] = np.nan
lag_features = lag_source[["State", "Year", "TB_lag1", "TB_lag2"]]
diag_base = filtered.merge(lag_features, on=["State", "Year"], how="left", validate="one_to_one")

pretty = {
    "TB_incidence_per_100k": "TB incidence",
    "Population_density_persons_per_km2": "Population density",
    "Average_Household_Size": "Estimated household size",
    "TB_lag1": "TB incidence lag 1 year",
    "TB_lag2": "TB incidence lag 2 years",
}
diag_cols = list(pretty.keys())
diag_numeric = diag_base[diag_cols].apply(pd.to_numeric, errors="coerce").rename(columns=pretty)
complete_diag = diag_numeric.dropna(how="any")
if len(diag_numeric.dropna(how="all")) >= 3:
    heatmap_data = diag_numeric.corr(method="pearson", min_periods=3)
    heat_col, scatter_col = st.columns([1, 1.45], gap="large")
    with heat_col:
        heat = px.imshow(
            heatmap_data, text_auto=".2f", aspect="auto", zmin=-1, zmax=1,
            color_continuous_scale=[[0, "#B91C1C"], [0.5, "#F8FAFC"], [1, PURPLE]],
            labels={"color": "Pearson r"},
        )
        heat.update_layout(title="Correlation heatmap | Pearson r", height=480,
                           margin=dict(l=10, r=10, t=60, b=95), paper_bgcolor=WHITE,
                           font=dict(family="Arial", color=INK, size=13))
        heat.update_xaxes(tickangle=-25, tickfont=dict(size=12, color=INK))
        heat.update_yaxes(tickfont=dict(size=12, color=INK))
        st.plotly_chart(heat, use_container_width=True, config={"displayModeBar": False})
    with scatter_col:
        matrix_data = diag_base.dropna(subset=[
            "TB_incidence_per_100k", "Population_density_persons_per_km2", "Average_Household_Size"
        ]).copy()
        if len(matrix_data) >= 3:
            matrix_data["Year group"] = matrix_data["Year"].astype(str)
            scatter_matrix = px.scatter_matrix(
                matrix_data,
                dimensions=["TB_incidence_per_100k", "Population_density_persons_per_km2", "Average_Household_Size"],
                color="Year group", hover_name="State",
                labels={
                    "TB_incidence_per_100k": "TB incidence / 100k",
                    "Population_density_persons_per_km2": "Population density / km2",
                    "Average_Household_Size": "Estimated persons / household",
                },
                color_discrete_sequence=px.colors.qualitative.Safe,
            )
            scatter_matrix.update_traces(diagonal_visible=False, marker=dict(size=5, opacity=.72))
            scatter_matrix.update_layout(title="Multivariate diagnostic scatter matrix", height=480,
                                         margin=dict(l=15, r=15, t=60, b=75), paper_bgcolor=WHITE,
                                         font=dict(family="Arial", color=INK, size=12))
            st.plotly_chart(scatter_matrix, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Insufficient complete observations for the scatter matrix.")

    st.markdown("#### OLS scatter plots with regression trendlines")
    dens_col, hh_col = st.columns(2, gap="large")
    with dens_col:
        density_data = diag_base.dropna(subset=["Population_density_persons_per_km2", "TB_incidence_per_100k"])
        if len(density_data) >= 3 and density_data["Population_density_persons_per_km2"].nunique() > 1:
            density_fig = px.scatter(
                density_data, x="Population_density_persons_per_km2", y="TB_incidence_per_100k",
                color="Year", hover_name="State", trendline="ols",
                labels={"Population_density_persons_per_km2": "Population density (persons / km2)",
                        "TB_incidence_per_100k": "TB incidence per 100,000"},
                color_continuous_scale="Purples",
            )
            st.plotly_chart(style_fig(density_fig, 390, "TB incidence vs population density | OLS"), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Not enough variation in population density for an OLS plot.")
    with hh_col:
        hh_data = diag_base.dropna(subset=["Average_Household_Size", "TB_incidence_per_100k"])
        if len(hh_data) >= 3 and hh_data["Average_Household_Size"].nunique() > 1:
            hh_fig = px.scatter(
                hh_data, x="Average_Household_Size", y="TB_incidence_per_100k",
                color="Year", hover_name="State", trendline="ols",
                labels={"Average_Household_Size": "Estimated persons per household",
                        "TB_incidence_per_100k": "TB incidence per 100,000"},
                color_continuous_scale="Purples",
            )
            st.plotly_chart(style_fig(hh_fig, 390, "TB incidence vs average household size | OLS"), use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Not enough matched household records for an OLS plot.")

    st.markdown("#### Lagged feature correlation")
    lag_rows = []
    for col, label in [("TB_lag1", "Previous-year TB incidence"), ("TB_lag2", "TB incidence two years earlier")]:
        pair = diag_base[["TB_incidence_per_100k", col]].apply(pd.to_numeric, errors="coerce").dropna()
        if len(pair) >= 3 and pair[col].nunique() > 1:
            lag_rows.append({
                "Lagged feature": label,
                "Pearson correlation": pair["TB_incidence_per_100k"].corr(pair[col]),
                "Matched state-year records": len(pair),
            })
    if lag_rows:
        lag_frame = pd.DataFrame(lag_rows)
        st.dataframe(lag_frame.style.format({"Pearson correlation": "{:.3f}"}), use_container_width=True, hide_index=True)
    else:
        st.info("Insufficient consecutive-year observations for lag correlation under the current filters.")
    if "TB incidence" in heatmap_data.index and "Population density" in heatmap_data.columns:
        dens_r = heatmap_data.loc["TB incidence", "Population density"]
        hh_r = heatmap_data.loc["TB incidence", "Estimated household size"]
        st.markdown(
            f'<div class="info-box"><b>Selected-data Pearson correlation:</b> TB incidence with population density = {dens_r:.3f}; '
            f'TB incidence with estimated household size = {hh_r:.3f}. Household size is an indirect context indicator, not a direct measure of overcrowding or shared-bedroom exposure.</div>',
            unsafe_allow_html=True,
        )
else:
    st.info("At least three observations are required for diagnostic correlation analysis.")

# -----------------------------------------------------------------------------
# 03 PREDICTIVE ANALYTICS
# -----------------------------------------------------------------------------
section(
    "03 | PREDICTIVE ANALYTICS — What will happen next?",
    "Logistic Regression evaluation from the supplied retrospective held-out test set for 2022–2024. These are test-set estimates, not live forecasts.",
)
risk_eval = risk_filtered.copy()
if not risk_eval.empty:
    y_true = risk_eval["Actual_Risk"].astype(int)
    y_pred = risk_eval["Predicted_Risk"].astype(int)
    y_prob = risk_eval["Risk_Probability"].astype(float)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    auc = roc_auc_score(y_true, y_prob) if y_true.nunique() == 2 else np.nan

    metric_cols = st.columns(5, gap="small")
    metric_values = [
        ("Accuracy", f"{accuracy * 100:.2f}%"),
        ("Precision (high class)", f"{precision:.2f}"),
        ("Recall (high class)", f"{recall:.2f}"),
        ("F1-score (high class)", f"{f1:.2f}"),
        ("ROC-AUC", f"{auc:.4f}" if pd.notna(auc) else "N/A"),
    ]
    for col, (label, value) in zip(metric_cols, metric_values):
        with col:
            st.metric(label, value)

    cm_col, roc_col = st.columns(2, gap="large")
    with cm_col:
        cm_fig = go.Figure(go.Heatmap(
            z=cm,
            x=["Predicted normal", "Predicted high"],
            y=["Actual normal", "Actual high"],
            text=cm, texttemplate="%{text}",
            colorscale=[[0, "#EEF2FF"], [0.55, "#A5B4FC"], [1, NAVY]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>Records: %{z}<extra></extra>",
        ))
        cm_fig.update_layout(title="Confusion matrix | Actual vs predicted", height=365,
                             paper_bgcolor=WHITE, plot_bgcolor=WHITE,
                             font=dict(family="Arial", color=INK, size=14),
                             margin=dict(l=20, r=20, t=60, b=45),
                             yaxis=dict(autorange="reversed", tickfont=dict(size=13, color=INK)),
                             xaxis=dict(tickfont=dict(size=13, color=INK)))
        st.plotly_chart(cm_fig, use_container_width=True, config={"displayModeBar": False})
    with roc_col:
        if y_true.nunique() == 2:
            fpr, tpr, _ = roc_curve(y_true, y_prob)
            roc_fig = go.Figure()
            roc_fig.add_trace(go.Scatter(
                x=fpr, y=tpr, mode="lines", name=f"Logistic Regression (AUC = {auc:.4f})",
                line=dict(color=PURPLE, width=3.5), fill="tozeroy", fillcolor="rgba(109,92,232,.10)",
            ))
            roc_fig.add_trace(go.Scatter(
                x=[0, 1], y=[0, 1], mode="lines", name="Random reference (AUC = 0.50)",
                line=dict(color="#64748B", width=2, dash="dash"),
            ))
            roc_fig.update_layout(title="Receiver operating characteristic (ROC)",
                                  xaxis_title="False positive rate", yaxis_title="True positive rate",
                                  height=365, paper_bgcolor=WHITE, plot_bgcolor=WHITE,
                                  font=dict(family="Arial", color=INK, size=14),
                                  margin=dict(l=55, r=20, t=60, b=55),
                                  xaxis=dict(range=[0, 1]), yaxis=dict(range=[0, 1]))
            st.plotly_chart(roc_fig, use_container_width=True, config={"displayModeBar": False})
        else:
            st.warning("ROC-AUC cannot be calculated for the selected test records because only one actual class is present.")
    st.markdown(
        f'<div class="info-box"><b>Evaluation sample:</b> {len(risk_eval)} retrospective state-year records; '
        f'{int((y_true == 0).sum())} actual normal and {int((y_true == 1).sum())} actual high-incidence records. '
        'The held-out sample is small; report these metrics as preliminary and do not interpret them as proven operational outbreak performance.</div>',
        unsafe_allow_html=True,
    )
else:
    st.info("No 2022–2024 retrospective test records match the current filters. Widen the year range or select more states to display model evaluation.")

# -----------------------------------------------------------------------------
# 04 PRESCRIPTIVE ANALYTICS
# -----------------------------------------------------------------------------
section(
    "04 | PRESCRIPTIVE ANALYTICS — What should we do about it?",
    "Convert model probabilities into transparent project-defined alert bands, a dynamic risk gauge and practical public-health monitoring response protocols.",
)
if not risk_filtered.empty:
    selected_risk = risk_filtered.sort_values("Risk_Probability", ascending=False).iloc[0]
    probability = float(selected_risk["Risk_Probability"])
    probability_pct = probability * 100
    if probability >= 0.75:
        band, band_color, alert_class = "Red - Critical", RED, "alert-high"
        alert_heading = "Priority surveillance review"
        actions = [
            "Validate the state-year source data and reporting completeness before interpreting the alert.",
            "Review recent TB incidence patterns and contact-investigation follow-up under current KKM protocols.",
            "Refer the signal to authorised public-health officers for local assessment; do not treat the model as an official diagnosis or outbreak declaration.",
            "Review whether diagnostic, treatment and follow-up capacity is adequate for the area.",
        ]
    elif probability >= 0.50:
        band, band_color, alert_class = "Amber - Moderate", AMBER, "alert-mid"
        alert_heading = "Enhanced surveillance monitoring"
        actions = [
            "Increase the frequency of routine trend review for the selected state or territory.",
            "Check whether the incidence pattern is sustained and verify reporting completeness.",
            "Review follow-up and contact-investigation status under current KKM guidance.",
            "Reassess when new official surveillance data becomes available.",
        ]
    else:
        band, band_color, alert_class = "Green - Normal", GREEN, "alert-low"
        alert_heading = "Continue routine surveillance"
        actions = [
            "Continue routine TB surveillance and treatment follow-up under current KKM guidance.",
            "Monitor annual incidence and reporting completeness for unexpected changes.",
            "Reassess the area when updated surveillance records or new risk signals become available.",
        ]

    gauge_col, actions_col = st.columns([1, 1.45], gap="large")
    with gauge_col:
        gauge = go.Figure(go.Indicator(
            mode="gauge+number", value=probability_pct,
            number={"suffix": "%", "font": {"size": 38, "color": NAVY, "family": "Arial"}},
            title={"text": f"Highest selected test-record probability<br><b>{html.escape(str(selected_risk['State']))} | {int(selected_risk['Year'])}</b>",
                   "font": {"size": 16, "color": NAVY, "family": "Arial"}},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%", "tickfont": {"size": 12, "color": INK}},
                "bar": {"color": band_color, "thickness": .28},
                "bgcolor": WHITE, "bordercolor": BORDER,
                "steps": [
                    {"range": [0, 50], "color": "#DCFCE7"},
                    {"range": [50, 75], "color": "#FEF3C7"},
                    {"range": [75, 100], "color": "#FEE2E2"},
                ],
                "threshold": {"line": {"color": PURPLE, "width": 4}, "thickness": .8, "value": alert_threshold * 100},
            },
        ))
        gauge.update_layout(height=360, margin=dict(l=20, r=20, t=90, b=15), paper_bgcolor=WHITE,
                            font=dict(family="Arial", color=INK, size=14))
        st.plotly_chart(gauge, use_container_width=True, config={"displayModeBar": False})
        st.markdown(
            f'<div class="info-box"><b>Project-defined risk bands:</b> Green &lt;50%; Amber 50% to &lt;75%; Red &ge;75%. '
            f'The purple gauge marker shows the adjustable alert sensitivity threshold ({alert_threshold:.2f}). '
            'These bands are not official KKM clinical or outbreak thresholds.</div>',
            unsafe_allow_html=True,
        )
    with actions_col:
        st.markdown(
            f'<div class="alert-box {alert_class}"><b>{alert_heading}</b><br>'
            f'<b>{html.escape(str(selected_risk["State"]))} · {int(selected_risk["Year"])} · {probability_pct:.2f}% model probability · {band}</b><br>'
            f'<span>{html.escape(str(selected_risk["Recommended_Action"]))}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown("#### Recommended action protocols")
        for idx, action in enumerate(actions, start=1):
            st.markdown(f"**{idx}.** {action}")
        st.markdown(
            '<div class="info-box">Decision-support examples for academic demonstration. Any real-world public-health response must be determined by authorised health authorities using current surveillance information and KKM protocols.</div>',
            unsafe_allow_html=True,
        )

    distribution = risk_filtered.copy()
    distribution["Dashboard risk band"] = pd.cut(
        distribution["Risk_Probability"],
        bins=[-0.000001, 0.50, 0.75, 1.000001],
        labels=["Green - Normal", "Amber - Moderate", "Red - Critical"],
        right=False,
    )
    counts = distribution["Dashboard risk band"].value_counts().reindex(
        ["Green - Normal", "Amber - Moderate", "Red - Critical"], fill_value=0
    ).rename_axis("Risk band").reset_index(name="Retrospective test records")
    dist_col, table_col = st.columns([0.85, 1.4], gap="large")
    with dist_col:
        risk_fig = px.bar(
            counts, x="Risk band", y="Retrospective test records", color="Risk band",
            color_discrete_map={"Green - Normal": GREEN, "Amber - Moderate": AMBER, "Red - Critical": RED},
            text="Retrospective test records",
        )
        risk_fig.update_traces(textposition="outside", cliponaxis=False)
        risk_fig.update_layout(title="Retrospective risk distribution", showlegend=False,
                               xaxis_title="Project-defined risk band", yaxis_title="Number of records")
        st.plotly_chart(style_fig(risk_fig, 350), use_container_width=True, config={"displayModeBar": False})
    with table_col:
        risk_table = risk_filtered.sort_values("Risk_Probability", ascending=False).copy()
        risk_table["Model probability"] = (risk_table["Risk_Probability"] * 100).map(lambda x: f"{x:.2f}%")
        risk_table["Dashboard risk band"] = pd.cut(
            risk_table["Risk_Probability"],
            bins=[-0.000001, 0.50, 0.75, 1.000001],
            labels=["Green - Normal", "Amber - Moderate", "Red - Critical"],
            right=False,
        ).astype(str)
        st.markdown('<div class="panel-title">State-level retrospective risk assessment</div>', unsafe_allow_html=True)
        st.dataframe(
            risk_table[["State", "Year", "TB_incidence_per_100k", "Dashboard risk band", "Model probability"]].rename(
                columns={"TB_incidence_per_100k": "TB incidence / 100k"}
            ),
            use_container_width=True, hide_index=True,
        )
else:
    st.info("No retrospective 2022–2024 risk records match the selected states and year range. Widen the year range or select additional states.")

# Compact data interpretation notes; no unrelated extra pages or features.
with st.expander("Data coverage, methodology and interpretation notes"):
    st.markdown(
        """
        - Historical TB file: 143 state-year observations across 15 geographical units for 2016–2025; coverage is unbalanced because W.P. Kuala Lumpur appears from 2023 in the included file.
        - TB new-case counts are available for 2025 only in the supplied historical file. Earlier years are represented by incidence rates, not case counts.
        - Population density for 2016–2020 is calculated using DOSM population and 2025 land area; 2021–2025 density values are identified in the source-method column as published DOSM density.
        - Estimated average household size is population divided by households for matched state-years. It is not a direct measure of overcrowding, shared bedrooms or household transmission.
        - Predictive records are retrospective held-out test-set predictions for 2022–2024, not live forecasts. Model probabilities and Green / Amber / Red bands are project-defined, not official KKM thresholds.
        - Annual state-level records do not support weekly outbreak forecasting. Correlation and OLS analyses are exploratory and do not prove causation.
        - This is an academic decision-support prototype, not a clinical tool or an official KKM surveillance system.
        """
    )

st.markdown(
    '<div class="footer-note"><b>BIT34503 Data Science Project · SDG 3 · Malaysia.</b> Academic decision-support prototype only. '
    'Retrospective model outputs are not live outbreak alerts and do not replace official KKM decisions.</div>',
    unsafe_allow_html=True,
)
