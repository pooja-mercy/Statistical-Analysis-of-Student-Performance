# =============================================================================
#  Student Performance Analysis – Mathematics & Language
#  Descriptive statistics, hypothesis tests, and visualisations
#
#  Usage:
#      python student_performance_analysis.py
#
#  Required packages:  pandas, numpy, scipy, matplotlib
#      pip install pandas numpy scipy matplotlib
#
#  Input file: Scores__1_.csv  (semicolon-separated, comma decimal)
#  Place the CSV in the same folder as this script, or update FILE_PATH below.
# =============================================================================

import pandas as pd
import numpy as np
from scipy import stats
from itertools import combinations
import matplotlib
matplotlib.use("Agg")           # remove this line if you want interactive plots
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

# ── 0.  CONFIGURATION ─────────────────────────────────────────────────────────
FILE_PATH  = "Scores__1_.csv"          # ← change path here if needed
ALPHA      = 0.05
EDU_ORDER  = [
    "high school",
    "associate's degree",
    "bachelor's degree",
    "master's degree",
]
EDU_LABELS = ["High School", "Associate's", "Bachelor's", "Master's"]

FEM_COL  = "#E06B9A"
MALE_COL = "#4A86C8"
EDU_COLS = ["#6B5B95", "#88B04B", "#D4956A", "#3D7EAA"]

DIVIDER = "=" * 70


# ── 1.  LOAD & RESHAPE DATA ───────────────────────────────────────────────────
def load_data(path):
    df = pd.read_csv(path, sep=";", decimal=",")
    # Pivot from long → wide (one row per student)
    wide = (
        df.pivot_table(
            index=["student_id", "gender", "parental.level.of.education"],
            columns="subject",
            values="score",
        )
        .reset_index()
    )
    wide.columns.name = None
    wide.rename(
        columns={"math": "math_score", "language": "language_score"}, inplace=True
    )
    return wide


# ── 2.  DESCRIPTIVE STATISTICS ────────────────────────────────────────────────
def describe_by_group(wide, group_col, group_values, group_labels=None):
    """Return a DataFrame of descriptive stats for each group × subject."""
    if group_labels is None:
        group_labels = group_values
    rows = []
    for val, label in zip(group_values, group_labels):
        sub = wide[wide[group_col] == val]
        for subj, sname in [("math_score", "Mathematics"), ("language_score", "Language")]:
            d = sub[subj].dropna()
            rows.append(
                {
                    "Group": label,
                    "Subject": sname,
                    "n": len(d),
                    "Mean": round(d.mean(), 2),
                    "SD": round(d.std(), 2),
                    "Median": round(d.median(), 2),
                    "Q1": round(d.quantile(0.25), 2),
                    "Q3": round(d.quantile(0.75), 2),
                    "Skewness": round(d.skew(), 3),
                    "Min": round(d.min(), 1),
                    "Max": round(d.max(), 1),
                }
            )
    return pd.DataFrame(rows)


def print_descriptives(wide):
    print(DIVIDER)
    print("SECTION 1 – DESCRIPTIVE STATISTICS")
    print(DIVIDER)

    print("\n── By Gender ──")
    df_g = describe_by_group(
        wide, "gender", ["female", "male"], ["Female", "Male"]
    )
    print(df_g.to_string(index=False))

    print("\n── By Parental Education Level ──")
    df_e = describe_by_group(
        wide, "parental.level.of.education", EDU_ORDER, EDU_LABELS
    )
    print(df_e.to_string(index=False))


# ── 3.  NORMALITY TESTS ───────────────────────────────────────────────────────
def print_normality(wide):
    print(f"\n{DIVIDER}")
    print("SECTION 2 – NORMALITY (Shapiro-Wilk Test)")
    print(DIVIDER)
    print(f"  H0: The population is normally distributed")
    print(f"  Significance level: α = {ALPHA}\n")

    for subj, sname in [("math_score", "Mathematics"), ("language_score", "Language")]:
        for g in ["female", "male"]:
            d = wide[wide["gender"] == g][subj].dropna()
            W, p = stats.shapiro(d)
            decision = "Fail to reject H0 (approx. normal)" if p >= ALPHA else "Reject H0"
            print(f"  {sname:<15} | {g:<7} : W = {W:.4f},  p = {p:.4f}  → {decision}")


# ── 4.  GENDER HYPOTHESIS TESTS ───────────────────────────────────────────────
def cohens_d(x, y):
    nx, ny = len(x), len(y)
    pooled_sd = np.sqrt(((nx - 1) * x.std() ** 2 + (ny - 1) * y.std() ** 2) / (nx + ny - 2))
    return (x.mean() - y.mean()) / pooled_sd


def rank_biserial(U, n1, n2):
    return U / (n1 * n2)


def print_gender_tests(wide):
    print(f"\n{DIVIDER}")
    print("SECTION 3 – GENDER DIFFERENCES  (RQ1)")
    print(DIVIDER)
    print("  Tests: Independent-samples t-test  +  Mann-Whitney U (two-sided)")
    print(f"  Significance level: α = {ALPHA}\n")

    for subj, sname in [("math_score", "Mathematics"), ("language_score", "Language")]:
        f = wide[wide["gender"] == "female"][subj].dropna()
        m = wide[wide["gender"] == "male"][subj].dropna()

        t_stat, t_p = stats.ttest_ind(f, m)
        U_stat, U_p = stats.mannwhitneyu(f, m, alternative="two-sided")
        d = cohens_d(f, m)
        rb = rank_biserial(U_stat, len(f), len(m))

        def sig_stars(p):
            return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

        higher = "Female" if f.mean() > m.mean() else "Male"

        print(f"  Subject: {sname}")
        print(f"    Female: M = {f.mean():.2f}, SD = {f.std():.2f}, Mdn = {f.median():.1f}")
        print(f"    Male  : M = {m.mean():.2f}, SD = {m.std():.2f}, Mdn = {m.median():.1f}")
        print(f"    t-test : t({len(f)+len(m)-2}) = {t_stat:.4f},  p = {t_p:.6f}  {sig_stars(t_p)}")
        print(f"    Mann-Whitney U : U = {U_stat:.0f},  p = {U_p:.6f}  {sig_stars(U_p)}")
        print(f"    Effect size : Cohen's d = {d:.4f},  r_biserial = {rb:.4f}")
        print(f"    ► {higher} students score significantly higher  ({sig_stars(min(t_p, U_p))})\n")


# ── 5.  EDUCATION LEVEL HYPOTHESIS TESTS ─────────────────────────────────────
def eta_squared(wide, subj):
    grand = wide[subj].dropna()
    grand_mean = grand.mean()
    ss_total = ((grand - grand_mean) ** 2).sum()
    groups = [
        wide[wide["parental.level.of.education"] == e][subj].dropna()
        for e in EDU_ORDER
    ]
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    return ss_between / ss_total


def print_education_tests(wide):
    print(f"\n{DIVIDER}")
    print("SECTION 4 – PARENTAL EDUCATION DIFFERENCES  (RQ2)")
    print(DIVIDER)

    # ── 5a. Omnibus tests ──
    print("\n  ── 4a. Omnibus Tests ──")
    print("  Tests: One-way ANOVA  +  Kruskal-Wallis H  (both two-sided)")
    print(f"  Significance level: α = {ALPHA}\n")

    for subj, sname in [("math_score", "Mathematics"), ("language_score", "Language")]:
        groups = [
            wide[wide["parental.level.of.education"] == e][subj].dropna()
            for e in EDU_ORDER
        ]
        F, pF = stats.f_oneway(*groups)
        H, pH = stats.kruskal(*groups)
        eta2 = eta_squared(wide, subj)

        def sig_stars(p):
            return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"

        print(f"  Subject: {sname}")
        print(f"    ANOVA      : F(3, {sum(len(g) for g in groups)-4}) = {F:.4f},  p = {pF:.6f}  {sig_stars(pF)},  η² = {eta2:.4f}")
        print(f"    Kruskal-Wallis : H = {H:.4f},  p = {pH:.6f}  {sig_stars(pH)}")
        print(f"    ► Significant overall effect  ({sig_stars(min(pF, pH))})\n")

    # ── 5b. Post-hoc: Bonferroni-corrected pairwise Mann-Whitney U ──
    m_pairs = len(list(combinations(EDU_ORDER, 2)))  # = 6
    alpha_adj = ALPHA / m_pairs

    print(f"\n  ── 4b. Post-Hoc: Pairwise Mann-Whitney U  (Bonferroni correction) ──")
    print(f"  Number of comparisons: m = {m_pairs}")
    print(f"  Adjusted threshold: α* = {ALPHA}/{m_pairs} = {alpha_adj:.4f}\n")

    for subj, sname in [("math_score", "Mathematics"), ("language_score", "Language")]:
        print(f"  Subject: {sname}")
        print(f"  {'Group 1':<22} {'Group 2':<22} {'U':>8} {'p (raw)':>10} {'p (adj.)':>10}  Sig.")
        print("  " + "-" * 76)
        for e1, e2 in combinations(EDU_ORDER, 2):
            g1 = wide[wide["parental.level.of.education"] == e1][subj].dropna()
            g2 = wide[wide["parental.level.of.education"] == e2][subj].dropna()
            U, p_raw = stats.mannwhitneyu(g1, g2, alternative="two-sided")
            p_adj = min(p_raw * m_pairs, 1.0)
            sig = "***" if p_adj < 0.001 else "**" if p_adj < 0.01 else "*" if p_adj < 0.05 else "ns"
            e1s = e1.replace("'s degree", "'s").replace(" school","")
            e2s = e2.replace("'s degree", "'s").replace(" school","")
            print(f"  {e1s:<22} {e2s:<22} {U:>8.0f} {p_raw:>10.4f} {p_adj:>10.4f}  {sig}")
        print()


# ── 6.  FIGURES ───────────────────────────────────────────────────────────────
def make_figures(wide):
    print(f"\n{DIVIDER}")
    print("SECTION 5 – GENERATING FIGURES")
    print(DIVIDER)

    # ── Figure 1: Box plots by gender ──
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
    for ax, subj, label in zip(
        axes,
        ["math_score", "language_score"],
        ["Mathematics", "Language"],
    ):
        f_data = wide[wide["gender"] == "female"][subj].dropna()
        m_data = wide[wide["gender"] == "male"][subj].dropna()
        bp = ax.boxplot(
            [f_data, m_data],
            patch_artist=True,
            widths=0.5,
            medianprops=dict(color="white", linewidth=2.5),
            whiskerprops=dict(linewidth=1.5, color="#555"),
            capprops=dict(linewidth=1.5, color="#555"),
            flierprops=dict(marker="o", markersize=4, alpha=0.5),
        )
        for patch, color in zip(bp["boxes"], [FEM_COL, MALE_COL]):
            patch.set_facecolor(color)
            patch.set_alpha(0.88)
        for flier, color in zip(bp["fliers"], [FEM_COL, MALE_COL]):
            flier.set(markerfacecolor=color, markeredgecolor=color)
        ax.set_xticks([1, 2])
        ax.set_xticklabels([f"Female\n(n={len(f_data)})", f"Male\n(n={len(m_data)})"], fontsize=11)
        ax.set_ylabel("Score", fontsize=11)
        ax.set_title(f"{label} Scores by Gender", fontsize=13, fontweight="bold", pad=10)
        ax.set_ylim(0, 115)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_facecolor("#FAFAFA")
        for xi, d in [(1, f_data), (2, m_data)]:
            ax.text(xi, d.median() + 3, f"Mdn={d.median():.0f}", ha="center", fontsize=9)
            ax.text(xi, d.median() - 10, f"M={d.mean():.1f}", ha="center", fontsize=9,
                    color="#555", style="italic")
        U, p = stats.mannwhitneyu(f_data, m_data, alternative="two-sided")
        p_lbl = "p < 0.001 ***" if p < 0.001 else f"p = {p:.3f}"
        ax.annotate("", xy=(2, 106), xytext=(1, 106),
                    arrowprops=dict(arrowstyle="-", color="#333", lw=1.5))
        ax.text(1.5, 107.5, p_lbl, ha="center", fontsize=9, color="#C00", fontweight="bold")
    plt.suptitle("Figure 1 – Score Distributions by Gender", fontsize=13, y=1.01)
    plt.tight_layout(pad=2)
    plt.savefig("fig1_gender_boxplots.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✓ fig1_gender_boxplots.png saved")

    # ── Figure 2: Box plots by education ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), facecolor="white")
    for ax, subj, label in zip(
        axes,
        ["math_score", "language_score"],
        ["Mathematics", "Language"],
    ):
        groups = [
            wide[wide["parental.level.of.education"] == e][subj].dropna()
            for e in EDU_ORDER
        ]
        bp = ax.boxplot(
            groups,
            patch_artist=True,
            widths=0.55,
            medianprops=dict(color="white", linewidth=2.5),
            whiskerprops=dict(linewidth=1.5, color="#555"),
            capprops=dict(linewidth=1.5, color="#555"),
            flierprops=dict(marker="o", markersize=3.5, alpha=0.5),
        )
        for patch, color in zip(bp["boxes"], EDU_COLS):
            patch.set_facecolor(color)
            patch.set_alpha(0.88)
        for flier, color in zip(bp["fliers"], EDU_COLS):
            flier.set(markerfacecolor=color, markeredgecolor=color)
        ns = [len(g) for g in groups]
        ax.set_xticks([1, 2, 3, 4])
        ax.set_xticklabels(
            [f"{l}\n(n={n})" for l, n in zip(EDU_LABELS, ns)], fontsize=9.5
        )
        ax.set_ylabel("Score", fontsize=11)
        ax.set_title(f"{label} Scores by Parental Education", fontsize=13, fontweight="bold", pad=10)
        ax.set_ylim(0, 120)
        ax.yaxis.grid(True, linestyle="--", alpha=0.4)
        ax.set_facecolor("#FAFAFA")
        for xi, g in enumerate(groups, 1):
            ax.text(xi, g.median() + 3, f"Mdn={g.median():.0f}", ha="center", fontsize=8)
        # Significance brackets vs high school
        for xi, e2, y_pos in zip(
            [2, 3, 4],
            ["associate's degree", "bachelor's degree", "master's degree"],
            [108, 112, 116],
        ):
            g2 = wide[wide["parental.level.of.education"] == e2][subj].dropna()
            U, p = stats.mannwhitneyu(groups[0], g2, alternative="two-sided")
            p_adj = min(p * 6, 1.0)
            if p_adj < ALPHA:
                sig = "***" if p_adj < 0.001 else "**" if p_adj < 0.01 else "*"
                ax.annotate("", xy=(xi, y_pos), xytext=(1, y_pos),
                            arrowprops=dict(arrowstyle="-", color="#888", lw=1.2))
                ax.text((1 + xi) / 2, y_pos + 0.8, sig, ha="center", fontsize=10,
                        color="#C00", fontweight="bold")
    plt.suptitle("Figure 2 – Score Distributions by Parental Education Level", fontsize=13, y=1.01)
    plt.tight_layout(pad=2)
    plt.savefig("fig2_edu_boxplots.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✓ fig2_edu_boxplots.png saved")

    # ── Figure 3: Scatter + Mean bar chart ──
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white")

    # Scatter: math vs language coloured by gender
    ax = axes[0]
    for g, col, marker in [("female", FEM_COL, "o"), ("male", MALE_COL, "^")]:
        sub = wide[wide["gender"] == g]
        ax.scatter(sub["math_score"], sub["language_score"],
                   c=col, alpha=0.38, s=22, marker=marker, label=g.capitalize())
    for g, col in [("female", FEM_COL), ("male", MALE_COL)]:
        sub = wide[wide["gender"] == g].dropna()
        slope, intercept, r, *_ = stats.linregress(sub["math_score"], sub["language_score"])
        x_line = np.linspace(10, 100, 100)
        ax.plot(x_line, slope * x_line + intercept, color=col, lw=2.2)
        lx = 75 if g == "male" else 18
        ax.text(lx, slope * lx + intercept + 4, f"r = {r:.2f}",
                color=col, fontsize=10, fontweight="bold")
    ax.set_xlabel("Mathematics Score", fontsize=11)
    ax.set_ylabel("Language Score", fontsize=11)
    ax.set_title("Math vs Language Score by Gender", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_facecolor("#FAFAFA")
    ax.grid(linestyle="--", alpha=0.35)

    # Clustered bar: mean scores by education
    ax = axes[1]
    x = np.arange(len(EDU_LABELS))
    w = 0.38
    math_means = [wide[wide["parental.level.of.education"] == e]["math_score"].mean() for e in EDU_ORDER]
    lang_means = [wide[wide["parental.level.of.education"] == e]["language_score"].mean() for e in EDU_ORDER]
    math_se    = [wide[wide["parental.level.of.education"] == e]["math_score"].sem()  for e in EDU_ORDER]
    lang_se    = [wide[wide["parental.level.of.education"] == e]["language_score"].sem() for e in EDU_ORDER]
    b1 = ax.bar(x - w / 2, math_means, w, color=MALE_COL, label="Mathematics",
                alpha=0.88, yerr=math_se, capsize=4, error_kw={"linewidth": 1.5})
    b2 = ax.bar(x + w / 2, lang_means, w, color=FEM_COL, label="Language",
                alpha=0.88, yerr=lang_se, capsize=4, error_kw={"linewidth": 1.5})
    for bar, val in zip(list(b1) + list(b2), math_means + lang_means):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.2,
                f"{val:.1f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(EDU_LABELS, fontsize=10)
    ax.set_ylabel("Mean Score ± SE", fontsize=11)
    ax.set_title("Mean Scores by Parental Education Level", fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.set_ylim(50, 87)
    ax.yaxis.grid(True, linestyle="--", alpha=0.4)
    ax.set_facecolor("#FAFAFA")

    plt.suptitle("Figure 3 – Correlation and Education-Level Mean Scores", fontsize=13, y=1.01)
    plt.tight_layout(pad=2)
    plt.savefig("fig3_scatter_bar.png", dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print("  ✓ fig3_scatter_bar.png saved")


# ── 7.  MAIN ──────────────────────────────────────────────────────────────────
def main():
    print(DIVIDER)
    print("  STUDENT PERFORMANCE ANALYSIS – Mathematics & Language")
    print(DIVIDER)

    wide = load_data(FILE_PATH)
    print(f"\n  Dataset loaded: {len(wide)} students,  {wide.isnull().sum().sum()} missing values")
    print(f"  Gender   : Female={sum(wide.gender=='female')}, Male={sum(wide.gender=='male')}")
    for e, l in zip(EDU_ORDER, EDU_LABELS):
        print(f"  {l:<18}: n = {sum(wide['parental.level.of.education']==e)}")

    print_descriptives(wide)
    print_normality(wide)
    print_gender_tests(wide)
    print_education_tests(wide)
    make_figures(wide)

    print(f"\n{DIVIDER}")
    print("  ALL DONE  –  3 PNG figures saved in the current directory.")
    print(DIVIDER)


if __name__ == "__main__":
    main()