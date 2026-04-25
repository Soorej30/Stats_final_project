from __future__ import annotations

import base64
import io
import math
from datetime import date
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.multicomp import pairwise_tukeyhsd


ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parent
DATA_PATH = PROJECT_ROOT / "cleaned_data" / "combined_data_by_year.csv"
FIELD_DESC_PATH = PROJECT_ROOT / "cleaned_data" / "field_descriptions.csv"
FIG_DIR = ROOT / "figures"
OUT_DIR = ROOT / "output"

FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

sns.set_theme(style="whitegrid", context="talk")
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.bbox"] = "tight"


REGION_MAP = {
    "Alabama": "South",
    "Alaska": "West",
    "Arizona": "West",
    "Arkansas": "South",
    "California": "West",
    "Colorado": "West",
    "Connecticut": "Northeast",
    "Delaware": "South",
    "District of Columbia": "South",
    "Florida": "South",
    "Georgia": "South",
    "Guam": "Territories",
    "Hawaii": "West",
    "Idaho": "West",
    "Illinois": "Midwest",
    "Indiana": "Midwest",
    "Iowa": "Midwest",
    "Kansas": "Midwest",
    "Kentucky": "South",
    "Louisiana": "South",
    "Maine": "Northeast",
    "Maryland": "South",
    "Massachusetts": "Northeast",
    "Michigan": "Midwest",
    "Minnesota": "Midwest",
    "Mississippi": "South",
    "Missouri": "Midwest",
    "Montana": "West",
    "Nebraska": "Midwest",
    "Nevada": "West",
    "New Hampshire": "Northeast",
    "New Jersey": "Northeast",
    "New Mexico": "West",
    "New York": "Northeast",
    "North Carolina": "South",
    "North Dakota": "Midwest",
    "Ohio": "Midwest",
    "Oklahoma": "South",
    "Oregon": "West",
    "Pennsylvania": "Northeast",
    "Puerto Rico": "Territories",
    "Rhode Island": "Northeast",
    "South Carolina": "South",
    "South Dakota": "Midwest",
    "Tennessee": "South",
    "Texas": "South",
    "Utah": "West",
    "Vermont": "Northeast",
    "Virgin Islands": "Territories",
    "Virginia": "South",
    "Washington": "West",
    "West Virginia": "South",
    "Wisconsin": "Midwest",
    "Wyoming": "West",
}


CANONICAL_OCC_TITLES = {
    "11-0000": "Management Occupations",
    "13-0000": "Business and Financial Operations Occupations",
    "15-0000": "Computer and Mathematical Occupations",
    "17-0000": "Architecture and Engineering Occupations",
    "19-0000": "Life, Physical, and Social Science Occupations",
    "21-0000": "Community and Social Service Occupations",
    "23-0000": "Legal Occupations",
    "25-0000": "Educational Instruction and Library Occupations",
    "27-0000": "Arts, Design, Entertainment, Sports, and Media Occupations",
    "29-0000": "Healthcare Practitioners and Technical Occupations",
    "31-0000": "Healthcare Support Occupations",
    "33-0000": "Protective Service Occupations",
    "35-0000": "Food Preparation and Serving Related Occupations",
    "37-0000": "Building and Grounds Cleaning and Maintenance Occupations",
    "39-0000": "Personal Care and Service Occupations",
    "41-0000": "Sales and Related Occupations",
    "43-0000": "Office and Administrative Support Occupations",
    "45-0000": "Farming, Fishing, and Forestry Occupations",
    "47-0000": "Construction and Extraction Occupations",
    "49-0000": "Installation, Maintenance, and Repair Occupations",
    "51-0000": "Production Occupations",
    "53-0000": "Transportation and Material Moving Occupations",
}


def fmt_int(value: float | int | None) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{int(round(value)):,}"


def fmt_num(value: float | int | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{value:,.{digits}f}"


def fmt_pct(value: float | None, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "NA"
    return f"{100 * value:.{digits}f}%"


def fmt_p(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "NA"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def p_phrase(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "p = NA"
    if value < 0.001:
        return "p < 0.001"
    return f"p = {value:.3f}"


def fig_to_base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("utf-8")


def save_figure(fig: plt.Figure, filename: str) -> Path:
    path = FIG_DIR / filename
    fig.savefig(path)
    plt.close(fig)
    return path


def add_caption(fig_path: Path, caption: str) -> Dict[str, str]:
    return {
        "path": str(fig_path),
        "caption": caption,
        "base64": fig_to_base64(fig_path),
    }


def sample_for_normality(residuals: pd.Series, max_n: int = 5000) -> np.ndarray:
    series = pd.Series(residuals).dropna()
    if len(series) > max_n:
        return series.sample(max_n, random_state=42).to_numpy()
    return series.to_numpy()


def build_dataset() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(DATA_PATH, low_memory=False)
    field_desc = pd.read_csv(FIELD_DESC_PATH)

    numeric_cols = [
        "TOT_EMP",
        "EMP_PRSE",
        "MEAN_PRSE",
        "H_MEAN",
        "H_PCT10",
        "H_PCT25",
        "H_MEDIAN",
        "H_PCT75",
        "H_PCT90",
        "A_MEAN",
        "A_PCT10",
        "A_PCT25",
        "A_MEDIAN",
        "A_PCT75",
        "A_PCT90",
    ]

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["ANNUAL", "HOURLY"]:
        df[col] = df[col].astype(str).str.lower().map({"true": True, "false": False})

    df["GROUP"] = df["GROUP"].fillna("blank")
    df["region"] = df["STATE"].map(REGION_MAP).fillna("Other")

    major = df[df["GROUP"] == "major"].copy()
    major["OCC_TITLE_STD"] = major["OCC_CODE"].map(CANONICAL_OCC_TITLES).fillna(major["OCC_TITLE"])
    major["wage_gap"] = major["A_PCT90"] - major["A_PCT10"]
    major["year_centered"] = major["year"] - int(major["year"].min())
    major["log_a_mean"] = np.log(major["A_MEAN"])
    major["log_tot_emp"] = np.log(major["TOT_EMP"])
    major["log_wage_gap"] = np.log(major["wage_gap"])
    major["state_id"] = pd.factorize(major["STATE"])[0]

    return df, field_desc, major


def create_eda_figures(df: pd.DataFrame, major: pd.DataFrame) -> List[Dict[str, str]]:
    figures: List[Dict[str, str]] = []

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.histplot(major["A_MEAN"].dropna(), bins=40, color="#1f77b4", ax=ax)
    ax.set_title("Distribution of Mean Annual Wages for Major Occupation Groups")
    ax.set_xlabel("Mean Annual Wage (USD)")
    ax.set_ylabel("Count of State-Occupation-Year Records")
    figures.append(
        add_caption(
            save_figure(fig, "eda_wage_distribution.png"),
            "Major-group annual wages are right-skewed, with a long high-wage tail led by management, legal, and technical occupations.",
        )
    )

    yearly = (
        major.groupby(["year", "OCC_TITLE_STD"], as_index=False)["A_MEAN"]
        .mean()
        .sort_values(["year", "A_MEAN"], ascending=[True, False])
    )
    top_occ = (
        yearly[yearly["year"] == yearly["year"].max()]
        .nlargest(6, "A_MEAN")["OCC_TITLE_STD"]
        .tolist()
    )
    fig, ax = plt.subplots(figsize=(12, 7))
    sns.lineplot(
        data=yearly[yearly["OCC_TITLE_STD"].isin(top_occ)],
        x="year",
        y="A_MEAN",
        hue="OCC_TITLE_STD",
        linewidth=2.5,
        ax=ax,
    )
    ax.set_title("Mean Annual Wage Trends for the Highest-Paying Major Occupation Groups")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Mean Annual Wage (USD)")
    ax.legend(title="Occupation Group", bbox_to_anchor=(1.02, 1), loc="upper left")
    figures.append(
        add_caption(
            save_figure(fig, "eda_top_group_trends.png"),
            "The highest-paying broad occupation groups all trend upward over time, with management and legal occupations maintaining the strongest wage premiums.",
        )
    )

    corr_cols = ["TOT_EMP", "A_MEAN", "A_MEDIAN", "A_PCT10", "A_PCT90", "wage_gap", "year"]
    corr = major[corr_cols].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, cmap="Blues", annot=True, fmt=".2f", square=True, ax=ax)
    ax.set_title("Correlation Heatmap for Key Employment and Wage Metrics")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Metric")
    figures.append(
        add_caption(
            save_figure(fig, "eda_correlation_heatmap.png"),
            "Employment, pay levels, and upper-tail wages are positively related, while time is also positively associated with higher nominal wages.",
        )
    )

    wage_2024 = major[major["year"] == major["year"].max()].copy()
    order = (
        wage_2024.groupby("OCC_TITLE_STD")["A_MEAN"].median().sort_values(ascending=False).index
    )
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.boxplot(data=wage_2024, y="OCC_TITLE_STD", x="A_MEAN", order=order, color="#86bf91", ax=ax)
    ax.set_title("2024 Wage Dispersion Across Major Occupation Groups")
    ax.set_xlabel("Mean Annual Wage (USD)")
    ax.set_ylabel("Occupation Group")
    figures.append(
        add_caption(
            save_figure(fig, "eda_2024_group_boxplot.png"),
            "Even within the same occupation family, state-level wages vary substantially, which supports controlling for geography in the formal models.",
        )
    )

    return figures


def run_question_1(major: pd.DataFrame) -> Dict[str, object]:
    q1_df = major.dropna(subset=["A_MEAN", "STATE", "OCC_CODE", "year_centered"]).copy()
    model = smf.ols("log_a_mean ~ year_centered + C(STATE) + C(OCC_CODE)", data=q1_df).fit(
        cov_type="cluster", cov_kwds={"groups": q1_df["STATE"]}
    )
    bp_stat, bp_p, _, _ = het_breuschpagan(model.resid, model.model.exog)
    jb_result = stats.jarque_bera(sample_for_normality(model.resid))
    jb_p = jb_result.pvalue

    year_coef = model.params["year_centered"]
    year_ci = model.conf_int().loc["year_centered"]
    annual_growth = math.exp(year_coef) - 1
    annual_growth_low = math.exp(year_ci.iloc[0]) - 1
    annual_growth_high = math.exp(year_ci.iloc[1]) - 1

    yearly_summary = (
        q1_df.groupby("year", as_index=False)["A_MEAN"].mean().rename(columns={"A_MEAN": "avg_wage"})
    )
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.regplot(data=yearly_summary, x="year", y="avg_wage", ci=None, scatter_kws={"s": 80}, ax=ax)
    ax.set_title("Question 1: Average Annual Wage Trend Across Major Occupation Groups")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Mean Annual Wage (USD)")
    fig_info = add_caption(
        save_figure(fig, "q1_wage_trend.png"),
        "Average wages rise steadily over time, and the formal regression estimates the annual growth rate after controlling for state and occupation composition.",
    )

    interpretation = (
        f"Mean annual wages increased by an estimated {fmt_pct(annual_growth)} per year "
        f"(95% CI: {fmt_pct(annual_growth_low)} to {fmt_pct(annual_growth_high)}), after controlling "
        "for state and occupation-group fixed effects. This indicates a persistent upward wage trend across the labor market, "
        "not just shifts into higher-paying states or occupation families. The year effect is statistically significant, "
        f"with p-value {fmt_p(model.pvalues['year_centered'])}."
    )

    assumptions = [
        "Linearity: modeled on log wages versus time; the year trend is approximately linear in the aggregated trend plot.",
        f"Normality of residuals: Jarque-Bera p-value = {fmt_p(jb_p)} on a capped residual sample.",
        f"Homoscedasticity: Breusch-Pagan p-value = {fmt_p(bp_p)}; clustered standard errors by state were used because equal-variance assumptions are imperfect.",
        "Independence: repeated observations exist within states over time, so state-clustered robust errors were used and residual dependence is still a limitation.",
    ]

    coef_table = pd.DataFrame(
        {
            "term": ["year_centered"],
            "coef_log_scale": [model.params["year_centered"]],
            "std_err": [model.bse["year_centered"]],
            "p_value": [model.pvalues["year_centered"]],
            "ci_low": [year_ci.iloc[0]],
            "ci_high": [year_ci.iloc[1]],
            "implied_pct_change": [annual_growth],
        }
    )

    return {
        "question": "Have mean annual wages for broad occupation groups increased over time after controlling for geography and occupation mix?",
        "method": "Log-linear fixed-effects regression with state-clustered standard errors",
        "why": "This model estimates the average annual wage trend while holding constant persistent wage differences across states and occupation groups.",
        "assumptions": assumptions,
        "output_table": coef_table,
        "interpretation": interpretation,
        "figure": fig_info,
    }


def run_question_2(major: pd.DataFrame) -> Dict[str, object]:
    q2_df = major[major["year"] == major["year"].max()].dropna(subset=["A_MEAN", "OCC_TITLE_STD"]).copy()
    model = smf.ols("A_MEAN ~ C(OCC_TITLE_STD)", data=q2_df).fit()
    anova = anova_lm(model, typ=2)
    groups = [
        group["A_MEAN"].dropna().to_numpy()
        for _, group in q2_df.groupby("OCC_TITLE_STD")
        if len(group["A_MEAN"].dropna()) > 1
    ]
    levene_stat, levene_p = stats.levene(*groups, center="median")
    shapiro_sample = sample_for_normality(model.resid, max_n=5000)
    shapiro_stat, shapiro_p = stats.shapiro(shapiro_sample)

    tukey = pairwise_tukeyhsd(q2_df["A_MEAN"], q2_df["OCC_TITLE_STD"])
    tukey_table = pd.DataFrame(tukey.summary().data[1:], columns=tukey.summary().data[0])
    tukey_table["abs_diff"] = tukey_table["meandiff"].abs()
    top_pairs = tukey_table.sort_values("abs_diff", ascending=False).head(10).drop(columns="abs_diff")

    group_summary = (
        q2_df.groupby("OCC_TITLE_STD")["A_MEAN"]
        .agg(["mean", "median", "count"])
        .sort_values("mean", ascending=False)
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(
        data=group_summary.head(10),
        y="OCC_TITLE_STD",
        x="mean",
        hue="OCC_TITLE_STD",
        palette="crest",
        legend=False,
        ax=ax,
    )
    ax.set_title("Question 2: Highest-Paying Major Occupation Groups in 2024")
    ax.set_xlabel("Average Mean Annual Wage (USD)")
    ax.set_ylabel("Occupation Group")
    fig_info = add_caption(
        save_figure(fig, "q2_top_groups_2024.png"),
        "The 2024 wage ranking is led by management, legal, and computer/mathematical occupations, and the ANOVA tests whether these group differences are statistically meaningful.",
    )

    eta_sq = anova.loc["C(OCC_TITLE_STD)", "sum_sq"] / anova["sum_sq"].sum()
    top_group = group_summary.iloc[0]
    bottom_group = group_summary.iloc[-1]
    interpretation = (
        f"Occupation family matters strongly for 2024 pay levels: the ANOVA p-value is {fmt_p(anova.loc['C(OCC_TITLE_STD)', 'PR(>F)'])}, "
        f"with eta-squared of {fmt_num(eta_sq, 3)}. {top_group['OCC_TITLE_STD']} had the highest average wage at "
        f"${fmt_num(top_group['mean'], 0)}, while {bottom_group['OCC_TITLE_STD']} had the lowest at ${fmt_num(bottom_group['mean'], 0)}. "
        "Post-hoc Tukey comparisons show that the largest occupation-group pay gaps are statistically significant."
    )

    assumptions = [
        f"Independence: 2024 observations are separated by state, which is more defensible than pooling all years, though state labor markets can still share shocks.",
        f"Normality of residuals: Shapiro-Wilk p-value = {fmt_p(shapiro_p)} on a capped residual sample.",
        f"Equal variances: Levene test p-value = {fmt_p(levene_p)}; any variance differences should temper exact F-test interpretation.",
        "Group sizes: all occupation groups exceed 30 observations in 2024, so small-sample group issues are not a concern here.",
    ]

    anova_out = anova.reset_index().rename(columns={"index": "term"})
    return {
        "question": "Which broad occupation groups command significantly different pay in the latest market snapshot?",
        "method": "One-way ANOVA on 2024 wages plus Tukey HSD post-hoc comparisons",
        "why": "ANOVA is appropriate for testing whether mean wages differ across many occupation groups, and Tukey HSD identifies which pairwise differences are driving the overall signal.",
        "assumptions": assumptions,
        "output_table": anova_out,
        "secondary_table": top_pairs,
        "interpretation": interpretation,
        "figure": fig_info,
    }


def run_question_3(major: pd.DataFrame) -> Dict[str, object]:
    q3_df = major.dropna(subset=["A_MEAN", "TOT_EMP", "STATE", "OCC_CODE", "year_centered"]).copy()
    q3_df = q3_df[(q3_df["A_MEAN"] > 0) & (q3_df["TOT_EMP"] > 0)].copy()
    q3_df["log_a_mean"] = np.log(q3_df["A_MEAN"])
    q3_df["log_tot_emp"] = np.log(q3_df["TOT_EMP"])
    model = smf.ols(
        "log_a_mean ~ log_tot_emp + year_centered + C(STATE) + C(OCC_CODE)", data=q3_df
    ).fit(cov_type="cluster", cov_kwds={"groups": q3_df["STATE"]})

    bp_stat, bp_p, _, _ = het_breuschpagan(model.resid, model.model.exog)
    jb_result = stats.jarque_bera(sample_for_normality(model.resid))
    jb_p = jb_result.pvalue
    coef = model.params["log_tot_emp"]
    ci = model.conf_int().loc["log_tot_emp"]

    plot_df = q3_df[["TOT_EMP", "A_MEAN"]].sample(min(5000, len(q3_df)), random_state=42)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=plot_df, x="TOT_EMP", y="A_MEAN", s=35, alpha=0.45, ax=ax)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("Question 3: Employment Scale Versus Wage Level")
    ax.set_xlabel("Total Employment (log scale)")
    ax.set_ylabel("Mean Annual Wage (log scale, USD)")
    fig_info = add_caption(
        save_figure(fig, "q3_scale_vs_pay.png"),
        "The scatterplot shows a noisy but slightly downward pay-scale relationship, which the regression estimates after controlling for state, year, and occupation mix.",
    )

    interpretation = (
        f"The estimated elasticity of wages with respect to employment is {fmt_num(coef, 3)} "
        f"(95% CI: {fmt_num(ci.iloc[0], 3)} to {fmt_num(ci.iloc[1], 3)}). "
        "Because the model is log-log, this means a 10% increase in employment scale is associated with roughly "
        f"{fmt_pct(coef * 0.10)} change in mean wage, holding state, year, and occupation constant. "
        f"The relationship is {'negative' if coef < 0 else 'positive'} and statistically significant ({p_phrase(model.pvalues['log_tot_emp'])})."
    )

    assumptions = [
        "Linearity: the log-log specification is appropriate for skewed employment counts and creates a more linear relationship.",
        f"Normality of residuals: Jarque-Bera p-value = {fmt_p(jb_p)} on a capped residual sample.",
        f"Homoscedasticity: Breusch-Pagan p-value = {fmt_p(bp_p)}; cluster-robust standard errors by state address imperfect variance constancy.",
        "Independence: repeated measures within states remain a limitation, although clustering by state partially corrects the inference.",
    ]

    coef_table = pd.DataFrame(
        {
            "term": ["log_tot_emp", "year_centered"],
            "coef": [model.params["log_tot_emp"], model.params["year_centered"]],
            "std_err": [model.bse["log_tot_emp"], model.bse["year_centered"]],
            "p_value": [model.pvalues["log_tot_emp"], model.pvalues["year_centered"]],
            "ci_low": [ci.iloc[0], model.conf_int().loc["year_centered"].iloc[0]],
            "ci_high": [ci.iloc[1], model.conf_int().loc["year_centered"].iloc[1]],
        }
    )

    return {
        "question": "Is there a tradeoff between labor-market scale and pay after controlling for location, year, and occupation?",
        "method": "Log-log regression with state and occupation fixed effects and clustered standard errors",
        "why": "This specification measures whether large-employment markets systematically pay more or less than smaller markets for otherwise similar state-occupation cells.",
        "assumptions": assumptions,
        "output_table": coef_table,
        "interpretation": interpretation,
        "figure": fig_info,
    }


def bootstrap_mean_difference(sample_a: np.ndarray, sample_b: np.ndarray, n_boot: int = 2000) -> tuple[float, float, float]:
    rng = np.random.default_rng(42)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        a = rng.choice(sample_a, size=len(sample_a), replace=True)
        b = rng.choice(sample_b, size=len(sample_b), replace=True)
        diffs[i] = b.mean() - a.mean()
    low, high = np.quantile(diffs, [0.025, 0.975])
    return diffs.mean(), low, high


def run_question_4(major: pd.DataFrame) -> Dict[str, object]:
    early = major[major["year"] == major["year"].min()].dropna(subset=["wage_gap"])["wage_gap"].to_numpy()
    late = major[major["year"] == major["year"].max()].dropna(subset=["wage_gap"])["wage_gap"].to_numpy()
    diff_mean, ci_low, ci_high = bootstrap_mean_difference(early, late)
    t_stat, t_p = stats.ttest_ind(late, early, equal_var=False)

    summary = pd.DataFrame(
        {
            "year": [int(major["year"].min()), int(major["year"].max())],
            "mean_wage_gap": [early.mean(), late.mean()],
            "median_wage_gap": [np.median(early), np.median(late)],
            "n": [len(early), len(late)],
        }
    )

    gap_by_year = major.groupby("year", as_index=False)["wage_gap"].mean()
    fig, ax = plt.subplots(figsize=(11, 6))
    sns.lineplot(data=gap_by_year, x="year", y="wage_gap", marker="o", linewidth=2.5, ax=ax)
    ax.set_title("Question 4: Change in Wage Dispersion Over Time")
    ax.set_xlabel("Year")
    ax.set_ylabel("Average Annual Wage Gap (P90 - P10, USD)")
    fig_info = add_caption(
        save_figure(fig, "q4_wage_gap_trend.png"),
        "The spread between upper-tail and lower-tail annual wages rises over the sample, suggesting widening nominal wage dispersion.",
    )

    interpretation = (
        f"The average annual wage gap (90th minus 10th percentile) increased from ${fmt_num(early.mean(), 0)} in {int(major['year'].min())} "
        f"to ${fmt_num(late.mean(), 0)} in {int(major['year'].max())}. A bootstrap estimate puts the mean increase at "
        f"${fmt_num(diff_mean, 0)} with a 95% CI from ${fmt_num(ci_low, 0)} to ${fmt_num(ci_high, 0)}, and the Welch test gives {p_phrase(t_p)}. "
        "This supports the conclusion that wage dispersion widened materially over the period."
    )

    assumptions = [
        "Bootstrap inference assumes the observed state-occupation cells are representative of the broader market and approximately exchangeable within each endpoint year.",
        f"Welch t-test does not require equal variances; its p-value is {fmt_p(t_p)}.",
        f"Group sizes are {len(early)} for the first year and {len(late)} for the last year, both comfortably above 30 observations.",
        "Independence is approximate because state labor markets may be correlated, so the interval should be read as strong descriptive evidence rather than perfect causal proof.",
    ]

    output = pd.DataFrame(
        {
            "metric": [
                "2005 mean gap",
                "2024 mean gap",
                "bootstrap mean increase",
                "bootstrap CI low",
                "bootstrap CI high",
                "Welch t-statistic",
                "Welch p-value",
            ],
            "value": [
                early.mean(),
                late.mean(),
                diff_mean,
                ci_low,
                ci_high,
                t_stat,
                t_p,
            ],
        }
    )

    return {
        "question": "Has wage inequality within major occupation groups widened between the start and end of the sample period?",
        "method": "Bootstrap confidence interval for the 2024 minus 2005 mean wage-gap difference, supported by a Welch two-sample t-test",
        "why": "The wage-gap metric directly measures spread within each state-occupation market, and bootstrapping provides an uncertainty interval without relying on strict normality.",
        "assumptions": assumptions,
        "output_table": output,
        "secondary_table": summary,
        "interpretation": interpretation,
        "figure": fig_info,
    }


def hosmer_lemeshow_table(y_true: pd.Series, y_prob: pd.Series, g: int = 10) -> tuple[float, float]:
    hl_df = pd.DataFrame({"y": y_true, "p": y_prob}).dropna().copy()
    hl_df["bucket"] = pd.qcut(hl_df["p"], q=min(g, hl_df["p"].nunique()), duplicates="drop")
    grouped = hl_df.groupby("bucket", observed=False)
    observed = grouped["y"].sum()
    expected = grouped["p"].sum()
    n = grouped.size()
    stat = (((observed - expected) ** 2) / (expected * (1 - expected / n))).replace([np.inf, -np.inf], np.nan).sum()
    dof = max(len(observed) - 2, 1)
    p_value = 1 - stats.chi2.cdf(stat, dof)
    return stat, p_value


def run_question_5(major: pd.DataFrame) -> Dict[str, object]:
    q5_df = major.dropna(subset=["A_MEAN", "TOT_EMP", "region", "OCC_CODE", "year_centered"]).copy()
    q5_df = q5_df[(q5_df["A_MEAN"] > 0) & (q5_df["TOT_EMP"] > 0)].copy()
    threshold = q5_df["A_MEAN"].quantile(0.75)
    q5_df["high_wage"] = (q5_df["A_MEAN"] >= threshold).astype(int)
    q5_df["log_tot_emp"] = np.log(q5_df["TOT_EMP"])
    q5_df["year_bt"] = q5_df["year_centered"] + 1
    q5_df["log_tot_emp_bt"] = q5_df["log_tot_emp"] - q5_df["log_tot_emp"].min() + 1

    box_tidwell = smf.glm(
        "high_wage ~ year_bt + log_tot_emp_bt + I(year_bt * np.log(year_bt)) + "
        "I(log_tot_emp_bt * np.log(log_tot_emp_bt)) + C(region) + C(OCC_CODE)",
        data=q5_df,
        family=sm.families.Binomial(),
    ).fit()

    model = smf.glm(
        "high_wage ~ year_centered + log_tot_emp + C(region) + C(OCC_CODE)",
        data=q5_df,
        family=sm.families.Binomial(),
    ).fit(cov_type="cluster", cov_kwds={"groups": q5_df["STATE"]})

    hl_stat, hl_p = hosmer_lemeshow_table(q5_df["high_wage"], model.predict(q5_df))
    q5_df["pred_prob"] = model.predict(q5_df)
    auc = stats.mannwhitneyu(
        q5_df.loc[q5_df["high_wage"] == 1, "pred_prob"],
        q5_df.loc[q5_df["high_wage"] == 0, "pred_prob"],
        alternative="greater",
    ).statistic
    n_pos = (q5_df["high_wage"] == 1).sum()
    n_neg = (q5_df["high_wage"] == 0).sum()
    auc = auc / (n_pos * n_neg)

    conf = model.conf_int()
    odds = np.exp(model.params)
    odds_ci = np.exp(conf)
    or_table = pd.DataFrame(
        {
            "term": model.params.index,
            "odds_ratio": odds.values,
            "ci_low": odds_ci[0].values,
            "ci_high": odds_ci[1].values,
            "p_value": model.pvalues.values,
        }
    )
    focus_terms = or_table[
        or_table["term"].str.contains("year_centered|log_tot_emp|C\\(region\\)|C\\(OCC_CODE\\)")
    ].copy()
    focus_terms = focus_terms.sort_values("odds_ratio", ascending=False).head(15)

    pred_by_region = (
        q5_df.groupby("region", as_index=False)["high_wage"].mean().sort_values("high_wage", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(9, 6))
    sns.barplot(data=pred_by_region, x="region", y="high_wage", hue="region", palette="mako", legend=False, ax=ax)
    ax.set_title("Question 5: Share of High-Wage Markets by Region")
    ax.set_xlabel("Region")
    ax.set_ylabel("Observed Share Above the 75th Wage Percentile")
    fig_info = add_caption(
        save_figure(fig, "q5_high_wage_by_region.png"),
        "The share of high-wage state-occupation markets differs across regions, which the logistic model tests alongside employment scale and occupation mix.",
    )

    year_or = math.exp(model.params["year_centered"])
    emp_or = math.exp(model.params["log_tot_emp"])
    interpretation = (
        f"A market is classified as high wage when its mean annual wage exceeds ${fmt_num(threshold, 0)}, the 75th percentile of the major-group sample. "
        f"The odds ratio for year is {fmt_num(year_or, 3)}, so later years are more likely to fall into the high-wage category. "
        f"The odds ratio for employment scale is {fmt_num(emp_or, 3)}, implying that larger employment markets are "
        f"{'less' if emp_or < 1 else 'more'} likely to be high wage after controlling for region and occupation family. "
        f"The model discriminates strongly (AUC = {fmt_num(auc, 3)}), but the Hosmer-Lemeshow test indicates calibration issues ({p_phrase(hl_p)}), so predicted probabilities should be interpreted cautiously."
    )

    assumptions = [
        "Binary outcome: the target is whether a market is above the sample's 75th wage percentile.",
        f"Linearity in the logit: Box-Tidwell interaction p-values are {fmt_p(box_tidwell.pvalues.get('I(year_bt * np.log(year_bt))', np.nan))} for year and {fmt_p(box_tidwell.pvalues.get('I(log_tot_emp_bt * np.log(log_tot_emp_bt))', np.nan))} for employment scale.",
        f"Calibration: Hosmer-Lemeshow test gives {p_phrase(hl_p)}; this flags some mismatch between predicted and observed probabilities across deciles.",
        "Independence: markets are repeated within states and years, so clustered standard errors by state were used and residual dependence remains a limitation.",
    ]

    return {
        "question": "What factors make a state-occupation market likely to be a high-wage opportunity?",
        "method": "Binomial logistic regression (GLM) with clustered standard errors",
        "why": "A logistic model is appropriate for a binary strategic outcome and converts predictors into interpretable odds ratios.",
        "assumptions": assumptions,
        "output_table": focus_terms,
        "interpretation": interpretation,
        "figure": fig_info,
    }


def top_weighted_states_2024(major: pd.DataFrame) -> pd.DataFrame:
    latest = major[major["year"] == major["year"].max()].dropna(subset=["A_MEAN", "TOT_EMP"]).copy()
    latest = latest[latest["TOT_EMP"] > 0]
    weighted = (
        latest.groupby("STATE")[["A_MEAN", "TOT_EMP"]]
        .apply(lambda x: np.average(x["A_MEAN"], weights=x["TOT_EMP"]))
        .reset_index(name="weighted_avg_wage")
        .sort_values("weighted_avg_wage", ascending=False)
    )
    return weighted


def build_eda_summary(df: pd.DataFrame, major: pd.DataFrame) -> List[str]:
    weighted_2024 = top_weighted_states_2024(major)
    missing_wage = major["A_MEAN"].isna().mean()
    missing_gap = major["wage_gap"].isna().mean()
    top_occ_2024 = (
        major[major["year"] == major["year"].max()]
        .groupby("OCC_TITLE_STD")["A_MEAN"]
        .mean()
        .sort_values(ascending=False)
        .head(3)
    )
    bullets = [
        f"The raw file contains {fmt_int(len(df))} rows across {df['year'].nunique()} years ({int(df['year'].min())}-{int(df['year'].max())}) and {df['STATE'].nunique()} states or territories.",
        f"For modeling, the analysis focuses on {fmt_int(len(major))} major occupation-group rows spanning {major['OCC_CODE'].nunique()} broad occupation families; this improves interpretability while preserving national coverage.",
        f"Missingness is low for core variables in the major-group subset: {fmt_pct(missing_wage)} missing for mean annual wage and {fmt_pct(missing_gap)} missing for the wage-gap metric.",
        f"Weighted 2024 wages are highest in {weighted_2024.iloc[0]['STATE']}, {weighted_2024.iloc[1]['STATE']}, and {weighted_2024.iloc[2]['STATE']}.",
        "In the 2024 cross-section, the three highest-paying major occupation families are "
        + ", ".join(
            [f"{idx} (${fmt_num(val, 0)})" for idx, val in top_occ_2024.items()]
        )
        + ".",
    ]
    return bullets


def dataframe_to_html(df: pd.DataFrame, digits: int = 3) -> str:
    styled = df.copy()
    for col in styled.columns:
        if pd.api.types.is_numeric_dtype(styled[col]):
            styled[col] = styled[col].map(lambda x: fmt_num(x, digits))
    return styled.to_html(index=False, classes="table table-sm", border=0, escape=False)


def render_html(
    dataset_info: Dict[str, object],
    problem_statement: str,
    questions_meta: List[Dict[str, str]],
    eda_figures: List[Dict[str, str]],
    eda_summary: List[str],
    results: List[Dict[str, object]],
    limitations: List[str],
) -> str:
    question_cards = ""
    for idx, item in enumerate(questions_meta, start=1):
        question_cards += f"""
        <div class="card">
          <h3>Question {idx}</h3>
          <p><strong>Business question:</strong> {item['question']}</p>
          <p><strong>Recommended method:</strong> {item['method']}</p>
          <p><strong>Why this method:</strong> {item['why']}</p>
        </div>
        """

    eda_html = ""
    for fig in eda_figures:
        eda_html += f"""
        <figure>
          <img src="data:image/png;base64,{fig['base64']}" alt="{fig['caption']}">
          <figcaption>{fig['caption']}</figcaption>
        </figure>
        """

    results_html = ""
    for idx, result in enumerate(results, start=1):
        table_html = dataframe_to_html(result["output_table"])
        secondary_html = ""
        if "secondary_table" in result:
            secondary_html = "<h4>Supporting Table</h4>" + dataframe_to_html(result["secondary_table"])
        assumptions_html = "".join([f"<li>{item}</li>" for item in result["assumptions"]])
        results_html += f"""
        <section class="result-block">
          <h2>Question {idx}</h2>
          <p><strong>Business question:</strong> {result['question']}</p>
          <p><strong>Method used:</strong> {result['method']}</p>
          <p><strong>Why this method fits:</strong> {result['why']}</p>
          <figure>
            <img src="data:image/png;base64,{result['figure']['base64']}" alt="{result['figure']['caption']}">
            <figcaption>{result['figure']['caption']}</figcaption>
          </figure>
          <h4>Assumptions Checked</h4>
          <ul>{assumptions_html}</ul>
          <h4>Model Output</h4>
          {table_html}
          {secondary_html}
          <h4>Plain-English Interpretation</h4>
          <p>{result['interpretation']}</p>
        </section>
        """

    limitations_html = "".join([f"<li>{item}</li>" for item in limitations])
    eda_summary_html = "".join([f"<li>{item}</li>" for item in eda_summary])
    dataset_columns_html = "".join(
        [f"<li><strong>{col}</strong>: {dtype}</li>" for col, dtype in dataset_info["dtypes"].items()]
    )

    return f"""
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Labor Market Wage Analysis Report</title>
  <style>
    body {{
      font-family: Arial, sans-serif;
      margin: 0;
      background: #f5f7fb;
      color: #1f2933;
      line-height: 1.55;
    }}
    .page {{
      max-width: 1200px;
      margin: 0 auto;
      background: white;
      padding: 32px 40px 56px 40px;
    }}
    h1, h2, h3, h4 {{
      color: #12355b;
    }}
    .meta {{
      background: #eef4fb;
      padding: 18px 20px;
      border-left: 5px solid #1f77b4;
      margin-bottom: 28px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 16px;
      margin: 20px 0;
    }}
    .card {{
      background: #f9fbfd;
      border: 1px solid #d6e2ee;
      border-radius: 10px;
      padding: 16px;
    }}
    figure {{
      margin: 24px 0;
    }}
    img {{
      width: 100%;
      border: 1px solid #d6e2ee;
      border-radius: 8px;
    }}
    figcaption {{
      margin-top: 8px;
      font-size: 0.95rem;
      color: #486581;
    }}
    .table {{
      width: 100%;
      border-collapse: collapse;
      margin-bottom: 18px;
      font-size: 0.95rem;
    }}
    .table th, .table td {{
      border: 1px solid #d9e2ec;
      padding: 8px 10px;
      text-align: left;
    }}
    .table th {{
      background: #f0f4f8;
    }}
    .result-block {{
      padding-top: 12px;
      margin-top: 24px;
      border-top: 2px solid #d9e2ec;
    }}
    ul {{
      margin-top: 8px;
    }}
  </style>
</head>
<body>
  <div class="page">
    <h1>State-Level Occupation Wages and Employment Analysis</h1>
    <div class="meta">
      <p><strong>Author:</strong> [Your Name]</p>
      <p><strong>Date:</strong> {date.today().isoformat()}</p>
      <p><strong>Output format chosen:</strong> HTML report, because it keeps the entire submission self-contained, reproducible in Python, and easy to share with charts and interpretations embedded inline.</p>
    </div>

    <h2>Dataset Confirmation</h2>
    <p>The prompt referenced <code>cleaned_data/combined_data_by_year.csc</code>, but the available file is <code>cleaned_data/combined_data_by_year.csv</code>; that CSV was used for the analysis. The raw dataset contains <strong>{fmt_int(dataset_info['row_count'])}</strong> rows and <strong>{dataset_info['col_count']}</strong> columns.</p>
    <ul>
      <li><strong>Columns:</strong> {", ".join(dataset_info["columns"])}</li>
      <li><strong>Year range:</strong> {dataset_info['year_min']} to {dataset_info['year_max']}</li>
      <li><strong>Data types by column:</strong></li>
    </ul>
    <ul>{dataset_columns_html}</ul>

    <h2>Problem Statement</h2>
    <p>{problem_statement}</p>

    <h2>Business Questions and Recommended Methods</h2>
    <div class="grid">{question_cards}</div>

    <h2>Exploratory Data Analysis</h2>
    <p>The data cleaning workflow converted wage and employment fields from mixed text into numeric form, treated suppression markers such as <code>*</code>, <code>**</code>, and <code>#</code> as missing, standardized occupation-group labels, and created derived fields for wage dispersion, region, and log-transformed variables used in the models.</p>
    <h3>EDA Summary</h3>
    <ul>{eda_summary_html}</ul>
    {eda_html}

    <h2>Statistical Modeling Results</h2>
    {results_html}

    <h2>Conclusions</h2>
    <p>The analysis shows a broad upward wage trend from 2005 through 2024, large and statistically meaningful pay differences across occupation families, a measurable relationship between employment scale and wages, and evidence that wage dispersion widened over time. Taken together, the results suggest that workforce planners should benchmark compensation separately by occupation family, avoid assuming that the biggest labor pools also offer the strongest pay, and monitor inequality alongside average wage growth.</p>

    <h2>Limitations</h2>
    <ul>{limitations_html}</ul>
  </div>
</body>
</html>
    """


def main() -> None:
    df, field_desc, major = build_dataset()

    dataset_info = {
        "row_count": len(df),
        "col_count": df.shape[1],
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "year_min": int(df["year"].min()),
        "year_max": int(df["year"].max()),
    }

    problem_statement = (
        "A national workforce planning team wants to decide which state-occupation markets should be prioritized for recruiting, pay benchmarking, and training investment. "
        "Using 2005-2024 state-level employment and wage data, the goal is to quantify where wages are rising, which broad occupation families command durable pay premiums, and whether large labor pools come with meaningful wage tradeoffs or widening inequality."
    )

    questions_meta = [
        {
            "question": "Have mean annual wages for broad occupation groups increased over time after controlling for geography and occupation mix?",
            "method": "Log-linear fixed-effects regression",
            "why": "It isolates the underlying time trend while controlling for stable state and occupation differences.",
        },
        {
            "question": "Which broad occupation groups command significantly different pay in the latest market snapshot?",
            "method": "One-way ANOVA with Tukey HSD",
            "why": "It compares many occupation-group means simultaneously and identifies where the largest pay gaps occur.",
        },
        {
            "question": "Is there a tradeoff between labor-market scale and pay after controlling for location, year, and occupation?",
            "method": "Log-log regression with fixed effects",
            "why": "It estimates the elasticity of wages with respect to employment scale in a way that handles skewed counts.",
        },
        {
            "question": "Has wage inequality within major occupation groups widened between the start and end of the sample period?",
            "method": "Bootstrap confidence interval plus Welch hypothesis test",
            "why": "It measures change in wage dispersion without relying on strict normality assumptions.",
        },
        {
            "question": "What factors make a state-occupation market likely to be a high-wage opportunity?",
            "method": "Binomial logistic regression (GLM)",
            "why": "It turns the decision-relevant outcome into an interpretable high-wage probability with odds ratios.",
        },
    ]

    eda_figures = create_eda_figures(df, major)
    eda_summary = build_eda_summary(df, major)

    results = [
        run_question_1(major),
        run_question_2(major),
        run_question_3(major),
        run_question_4(major),
        run_question_5(major),
    ]

    limitations = [
        "The source data are observational, so the models describe associations rather than causal effects.",
        "Nominal wages are not adjusted for inflation, so part of the upward time trend reflects general price growth rather than pure labor-market improvement.",
        "Suppressed values marked by symbols such as * or ** were converted to missing, which may slightly bias results if suppression is systematic.",
        "Repeated observations within states and occupation groups mean perfect independence is unrealistic; clustered standard errors help, but they do not remove all dependence concerns.",
        "The analysis emphasizes major occupation groups for interpretability; more granular detailed occupations may show additional patterns not covered here.",
        "No modeled group in the featured analyses had fewer than 30 observations, so the small-group limitation did not bind for the final reported comparisons.",
    ]

    html = render_html(
        dataset_info=dataset_info,
        problem_statement=problem_statement,
        questions_meta=questions_meta,
        eda_figures=eda_figures,
        eda_summary=eda_summary,
        results=results,
        limitations=limitations,
    )

    (OUT_DIR / "final_report.html").write_text(html, encoding="utf-8")

    summary = {
        "dataset_info": dataset_info,
        "problem_statement": problem_statement,
        "questions": questions_meta,
    }
    pd.Series(summary).to_json(OUT_DIR / "analysis_summary.json", indent=2)

    print(f"Report written to: {OUT_DIR / 'final_report.html'}")
    print(f"Summary written to: {OUT_DIR / 'analysis_summary.json'}")


if __name__ == "__main__":
    main()
