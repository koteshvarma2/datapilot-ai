from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
from scipy import stats
from models.analytics import DescriptiveStats, HypothesisTestResult


def compute_descriptive_stats(df: pd.DataFrame) -> List[DescriptiveStats]:
    results: List[DescriptiveStats] = []
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for col in num_cols:
        s = df[col].dropna()
        if len(s) < 2:
            continue
        try:
            mode_series = s.mode()
            mode_val = round(float(mode_series.iloc[0]), 3) if not mode_series.empty else None
            mean_val = round(float(s.mean()), 3)
            median_val = round(float(s.median()), 3)
            variance_val = round(float(s.var(ddof=1)), 3)
            std_val = round(float(s.std(ddof=1)), 3)
            raw_skew = float(stats.skew(s, bias=False)) if len(s) > 2 and std_val > 0 else 0.0
            raw_kurt = float(stats.kurtosis(s, bias=False)) if len(s) > 3 and std_val > 0 else 0.0
            skew_val = round(raw_skew, 3) if np.isfinite(raw_skew) else 0.0
            kurt_val = round(raw_kurt, 3) if np.isfinite(raw_kurt) else 0.0
            min_val = round(float(s.min()), 3)
            max_val = round(float(s.max()), 3)
            q25 = round(float(s.quantile(0.25)), 3)
            q75 = round(float(s.quantile(0.75)), 3)

            results.append(
                DescriptiveStats(
                    column=str(col),
                    count=int(len(s)),
                    mean=mean_val,
                    median=median_val,
                    mode=mode_val,
                    variance=variance_val,
                    std_dev=std_val,
                    skewness=skew_val,
                    kurtosis=kurt_val,
                    min_val=min_val,
                    max_val=max_val,
                    q25=q25,
                    q75=q75,
                )
            )
        except Exception:
            continue
    return results


def run_hypothesis_tests(df: pd.DataFrame) -> List[HypothesisTestResult]:
    tests: List[HypothesisTestResult] = []
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and 2 <= df[c].nunique() <= 10]

    # 1. Independent T-Test & Mann-Whitney U Test (compare lead numeric across binary category)
    if num_cols and cat_cols:
        target_num = num_cols[0]
        binary_cats = [c for c in cat_cols if df[c].nunique() == 2]
        cat_col = binary_cats[0] if binary_cats else cat_cols[0]
        
        groups = [group.dropna().values for _, group in df.groupby(cat_col)[target_num] if len(group.dropna()) >= 3]
        if len(groups) >= 2:
            g1, g2 = groups[0], groups[1]
            # T-Test
            try:
                t_stat, p_val = stats.ttest_ind(g1, g2, equal_var=False)
                if np.isfinite(t_stat) and np.isfinite(p_val):
                    sig = bool(p_val < 0.05)
                    conclusion = (
                        f"Statistically significant difference detected (p = {p_val:.4f} < 0.05). Means differ across groups."
                        if sig
                        else f"No statistically significant difference observed (p = {p_val:.4f} >= 0.05). Null hypothesis holds."
                    )
                    tests.append(
                        HypothesisTestResult(
                            test_type="T-Test",
                            name=f"Welch's Two-Sample T-Test ({target_num} by {cat_col})",
                            variable_1=str(target_num),
                            variable_2=str(cat_col),
                            statistic=round(float(t_stat), 4),
                            p_value=round(float(p_val), 4),
                            conclusion=conclusion,
                            is_significant=sig,
                        )
                    )
            except Exception:
                pass

            # Mann-Whitney U Test
            try:
                u_stat, u_pval = stats.mannwhitneyu(g1, g2, alternative="two-sided")
                if np.isfinite(u_stat) and np.isfinite(u_pval):
                    sig = bool(u_pval < 0.05)
                    conclusion = (
                        f"Non-parametric distribution shifts significantly (p = {u_pval:.4f} < 0.05)."
                        if sig
                        else f"Distributions of both cohorts are stochastically equal (p = {u_pval:.4f} >= 0.05)."
                    )
                    tests.append(
                        HypothesisTestResult(
                            test_type="Mann Whitney U Test",
                            name=f"Mann-Whitney U Test ({target_num} by {cat_col})",
                            variable_1=str(target_num),
                            variable_2=str(cat_col),
                            statistic=round(float(u_stat), 4),
                            p_value=round(float(u_pval), 4),
                            conclusion=conclusion,
                            is_significant=sig,
                        )
                    )
            except Exception:
                pass

    # 2. ANOVA (One-way Analysis of Variance across multi-level category)
    if num_cols and cat_cols:
        target_num = num_cols[0]
        multi_cats = [c for c in cat_cols if df[c].nunique() >= 3]
        if multi_cats:
            m_cat = multi_cats[0]
            groups = [group.dropna().values for _, group in df.groupby(m_cat)[target_num] if len(group.dropna()) >= 3]
            if len(groups) >= 3:
                try:
                    f_stat, p_val = stats.f_oneway(*groups)
                    if np.isfinite(f_stat) and np.isfinite(p_val):
                        sig = bool(p_val < 0.05)
                        conclusion = (
                            f"Significant variance across groups (F = {f_stat:.2f}, p = {p_val:.4f}). At least one category mean differs."
                            if sig
                            else f"Group means are homogeneous across {m_cat} categories (p = {p_val:.4f})."
                        )
                        tests.append(
                            HypothesisTestResult(
                                test_type="ANOVA",
                                name=f"One-Way ANOVA ({target_num} across {m_cat} categories)",
                                variable_1=str(target_num),
                                variable_2=str(m_cat),
                                statistic=round(float(f_stat), 4),
                                p_value=round(float(p_val), 4),
                                conclusion=conclusion,
                                is_significant=sig,
                            )
                        )
                except Exception:
                    pass

    # 3. Chi-Square Test of Independence (between two categorical fields)
    if len(cat_cols) >= 2:
        c1, c2 = cat_cols[0], cat_cols[1]
        try:
            contingency = pd.crosstab(df[c1], df[c2])
            chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
            sig = bool(p_val < 0.05)
            conclusion = (
                f"Significant association between {c1} and {c2} (Chi2 = {chi2:.2f}, p = {p_val:.4f} < 0.05)."
                if sig
                else f"Independence confirmed between {c1} and {c2} (p = {p_val:.4f} >= 0.05)."
            )
            tests.append(
                HypothesisTestResult(
                    test_type="Chi-Square Test",
                    name=f"Chi-Square Test of Independence ({c1} vs {c2})",
                    variable_1=str(c1),
                    variable_2=str(c2),
                    statistic=round(float(chi2), 4),
                    p_value=round(float(p_val), 4),
                    conclusion=conclusion,
                    is_significant=sig,
                )
            )
        except Exception:
            pass

    # If no tests generated due to small dataset or unique structure, provide default one-sample t-test
    if not tests and num_cols:
        target_num = num_cols[0]
        s = df[target_num].dropna()
        if len(s) >= 3:
            try:
                t_stat, p_val = stats.ttest_1samp(s, popmean=float(s.mean() * 0.9))
                tests.append(
                    HypothesisTestResult(
                        test_type="T-Test",
                        name=f"One-Sample T-Test ({target_num} vs benchmark mean)",
                        variable_1=str(target_num),
                        variable_2=None,
                        statistic=round(float(t_stat), 4),
                        p_value=round(float(p_val), 4),
                        conclusion=f"Benchmark divergence test evaluated with p = {p_val:.4f}.",
                        is_significant=bool(p_val < 0.05),
                    )
                )
            except Exception:
                pass

    return tests
