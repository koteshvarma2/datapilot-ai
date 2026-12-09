import json
import re
import sqlite3
from typing import Any, Dict, List, Optional
import httpx
import pandas as pd
from models.analytics import BusinessInsightItem, ChatAssistantResponse, RunSqlResponse, TestApiKeyResponse
from services.auth_service import default_model_for_provider, detect_provider_from_key
from services.profiler import clean_val


def generate_business_insights(df: pd.DataFrame, target_col: Optional[str] = None) -> List[BusinessInsightItem]:
    """Generates dataset-grounded strategic recommendations across 8 enterprise analytical domains."""
    n_rows = max(1, len(df))
    n_cols = len(df.columns)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in df.columns if c not in num_cols and 1 < df[c].nunique(dropna=True) <= 30]
    target = _resolve_target(df, target_col)
    non_target_nums = [c for c in num_cols if c != target]
    lead_num = non_target_nums[0] if non_target_nums else (num_cols[0] if num_cols else None)
    lead_cat = cat_cols[0] if cat_cols else None

    # 1. Value Concentration (Pareto)
    if lead_num:
        s_num = pd.to_numeric(df[lead_num], errors="coerce").dropna()
        if not s_num.empty and float(s_num.std() or 0.0) > 1e-9:
            # Shift to non-negative scale when data contains negatives or is z-scored (mean ~ 0)
            s_min = float(s_num.min())
            s_pos = (s_num - s_min) if (s_min < 0 or float(s_num.sum()) <= 0) else s_num
            total_pos = float(s_pos.sum())
            top_n = max(1, len(s_pos) // 5)
            top_share = round(min(100.0, max(0.0, float(s_pos.nlargest(top_n).sum() / max(1e-9, total_pos) * 100.0))), 1)
            p75 = clean_val(s_num.quantile(0.75))
            mean_v = clean_val(s_num.mean())
            ins_1 = BusinessInsightItem(
                category="Value Concentration",
                title=f"Top 20% Cohort Drives {top_share}% of {lead_num} Range",
                description=f"Across {len(s_num):,} valid records, {lead_num} averages {mean_v} (75th pct: {p75}). The top quintile accounts for {top_share}% of normalized volume.",
                impact_score=round(min(98.0, max(65.0, 55.0 + top_share * 0.45)), 1),
                suggested_action=f"Prioritize high-leverage workflows for records exceeding {p75} in {lead_num}.",
                urgency="High" if top_share >= 35 else "Medium",
            )
        else:
            ins_1 = BusinessInsightItem(
                category="Value Concentration",
                title=f"Baseline Distribution Profile for {lead_num}",
                description=f"{lead_num} contains {len(df):,} rows with uniform or zero-centered variance.",
                impact_score=72.0,
                suggested_action=f"Monitor {lead_num} thresholds as new production records arrive.",
                urgency="Medium",
            )
    else:
        ins_1 = BusinessInsightItem(
            category="Value Concentration",
            title="Categorical-Dominant Schema Detected",
            description=f"Dataset comprises {n_cols} non-numeric features across {n_rows:,} rows; frequency-weighted encoding is recommended.",
            impact_score=76.0,
            suggested_action="Apply target or frequency encoding on high-cardinality categorical columns.",
            urgency="Medium",
        )

    # 2. Primary Target Driver
    top_driver_txt = f"`{target}` shows balanced distribution across {n_rows:,} rows."
    driver_score = 84.0
    driver_action = f"Use top-ranked SHAP features to monitor `{target}` shifts."
    if target in num_cols and len(num_cols) >= 2:
        corrs = df[num_cols].corr(numeric_only=True)[target].drop(labels=[target], errors="ignore").dropna()
        if not corrs.empty:
            best_f = str(corrs.abs().idxmax())
            best_r = float(corrs[best_f])
            direction = "positive" if best_r >= 0 else "inverse"
            top_driver_txt = f"`{best_f}` exhibits the strongest {direction} linear correlation with `{target}` (r = {best_r:+.3f})."
            driver_score = round(min(97.0, 68.0 + abs(best_r) * 28.0), 1)
            driver_action = f"Track `{best_f}` as a leading indicator when forecasting or optimizing `{target}`."
    elif target in df.columns and lead_num:
        grp = df.groupby(target, dropna=True)[lead_num].mean().dropna()
        if len(grp) >= 2:
            hi_lbl, lo_lbl = str(grp.idxmax()), str(grp.idxmin())
            hi_val, lo_val = clean_val(grp.max()), clean_val(grp.min())
            top_driver_txt = f"`{lead_num}` separates `{target}` classes: '{hi_lbl}' averages {hi_val} vs '{lo_lbl}' at {lo_val}."
            driver_score = 88.5
            driver_action = f"Leverage `{lead_num}` decision thresholds to segment `{target}` outcomes."
    ins_2 = BusinessInsightItem(
        category="Outcome Drivers",
        title=f"Primary Predictive Signal for {target}",
        description=top_driver_txt,
        impact_score=driver_score,
        suggested_action=driver_action,
        urgency="Critical" if driver_score >= 88 else "High",
    )

    # 3. Data Quality & Completeness Risk
    missing_total = int(df.isna().sum().sum())
    dup_total = int(df.duplicated().sum())
    missing_pct = round(missing_total / max(1, n_rows * max(1, n_cols)) * 100.0, 2)
    worst_col = df.isna().sum().idxmax() if missing_total > 0 else None
    worst_cnt = int(df[worst_col].isna().sum()) if worst_col is not None else 0
    ins_3 = BusinessInsightItem(
        category="Data Quality & Risk",
        title="Completeness & Duplicate Integrity Audit",
        description=(
            f"Detected {missing_total:,} missing cells ({missing_pct}% of matrix) and {dup_total:,} duplicate rows. "
            + (f"Highest null concentration is in `{worst_col}` ({worst_cnt:,} missing)." if worst_col else "All columns are 100% populated.")
        ),
        impact_score=round(min(96.0, 74.0 + missing_pct * 1.2 + (5.0 if dup_total > 0 else 0.0)), 1),
        suggested_action="Run Section 02 Automated Cleaning (KNN/Median imputation & deduplication) before production export."
        if (missing_total > 0 or dup_total > 0)
        else "Schema completeness is 100%; maintain upstream validation checks.",
        urgency="Critical" if missing_pct > 5 else ("High" if missing_total > 0 or dup_total > 0 else "Low"),
    )

    # 4. Anomaly & Outlier Detection (IQR)
    outlier_cnt = 0
    outlier_col = lead_num or "numeric features"
    if lead_num:
        s_out = pd.to_numeric(df[lead_num], errors="coerce").dropna()
        if len(s_out) >= 4:
            q1, q3 = float(s_out.quantile(0.25)), float(s_out.quantile(0.75))
            iqr = q3 - q1
            if iqr > 0:
                outlier_cnt = int(((s_out < q1 - 1.5 * iqr) | (s_out > q3 + 1.5 * iqr)).sum())
    outlier_pct = round(outlier_cnt / n_rows * 100.0, 2)
    ins_4 = BusinessInsightItem(
        category="Anomaly Detection",
        title=f"IQR Outlier Scan on {outlier_col}",
        description=f"Identified {outlier_cnt:,} statistical outliers ({outlier_pct}% of rows) outside 1.5x IQR bounds in `{outlier_col}`.",
        impact_score=round(min(95.0, 72.0 + outlier_pct * 2.0), 1),
        suggested_action=f"Review flagged extreme records in Section 08 Autoencoder Anomaly Detection or apply IQR capping.",
        urgency="High" if outlier_pct >= 3.0 else "Medium",
    )

    # 5. Trend & Half-Split Drift
    trend_desc = f"Dataset has {n_rows:,} sequential records across {n_cols} dimensions."
    trend_score = 78.0
    if lead_num and n_rows >= 6:
        s_tr = pd.to_numeric(df[lead_num], errors="coerce").dropna()
        if len(s_tr) >= 6:
            half = len(s_tr) // 2
            m1, m2 = float(s_tr.iloc[:half].mean()), float(s_tr.iloc[half:].mean())
            pct_shift = round(((m2 - m1) / max(1e-9, abs(m1))) * 100.0, 1) if abs(m1) > 1e-9 else 0.0
            trend_desc = f"Comparing first half (mean={clean_val(m1)}) vs second half (mean={clean_val(m2)}) of `{lead_num}` shows a {pct_shift:+.1f}% shift."
            trend_score = round(min(93.0, 72.0 + abs(pct_shift) * 0.4), 1)
    ins_5 = BusinessInsightItem(
        category="Trend & Stability",
        title=f"Longitudinal Stability of {lead_num or 'Dataset'}",
        description=trend_desc,
        impact_score=trend_score,
        suggested_action="Monitor rolling KS-test and PSI scores in Section 10 MLOps to catch covariate shift early.",
        urgency="High" if trend_score >= 85 else "Medium",
    )

    # 6. Dispersion & Skewness
    skew_desc = f"{len(num_cols)} numeric and {len(cat_cols)} categorical columns available for modeling."
    if lead_num:
        s_sk = pd.to_numeric(df[lead_num], errors="coerce").dropna()
        if len(s_sk) >= 3:
            sk_val = round(float(s_sk.skew()), 2)
            std_v = clean_val(s_sk.std())
            skew_desc = f"`{lead_num}` has std={std_v} and skewness={sk_val} ({'right-skewed' if sk_val > 0.5 else 'left-skewed' if sk_val < -0.5 else 'roughly symmetric'})."
    ins_6 = BusinessInsightItem(
        category="Distribution Geometry",
        title=f"Skewness & Variance Profile ({lead_num or 'Schema'})",
        description=skew_desc,
        impact_score=80.5,
        suggested_action="Use RobustScaler or log-transform for skewed numeric features when training linear or neural models.",
        urgency="Medium",
    )

    # 7. Segment / Cohort Differentiation
    if lead_cat and lead_num:
        vc = df[lead_cat].astype(str).value_counts()
        top_cat, top_cnt = str(vc.index[0]), int(vc.iloc[0])
        top_pct = round(top_cnt / n_rows * 100.0, 1)
        seg_means = df.groupby(lead_cat, dropna=True)[lead_num].mean().dropna()
        spread_txt = ""
        if len(seg_means) >= 2:
            spread_txt = f" `{lead_num}` ranges from {clean_val(seg_means.min())} ({seg_means.idxmin()}) to {clean_val(seg_means.max())} ({seg_means.idxmax()})."
        ins_7 = BusinessInsightItem(
            category="Segment Intelligence",
            title=f"Cohort Breakdown by {lead_cat}",
            description=f"'{top_cat}' is the largest segment at {top_pct}% ({top_cnt:,} rows).{spread_txt}",
            impact_score=86.0,
            suggested_action=f"Benchmark segment-level KPIs across `{lead_cat}` and tailor interventions to underperforming cohorts.",
            urgency="High",
        )
    else:
        ins_7 = BusinessInsightItem(
            category="Segment Intelligence",
            title="Unsupervised Clustering Readiness",
            description=f"No low-cardinality categorical grouping column found; KMeans/GMM clustering in Section 06 can discover latent cohorts.",
            impact_score=79.0,
            suggested_action="Inspect PCA cluster scatter and inertia elbow curves in Section 06.",
            urgency="Medium",
        )

    # 8. Modeling & Deployment Readiness
    ins_8 = BusinessInsightItem(
        category="MLOps & Deployment",
        title=f"Production Pipeline Strategy for {n_rows:,} Records",
        description=f"Schema has {len(num_cols)} numeric and {len(cat_cols)} categorical features targeting `{target}`. Tree ensembles and TabularResNet are ready for benchmarking.",
        impact_score=89.0,
        suggested_action="Compare AutoML Champion (Section 06) vs TabularResNet (Section 08) and deploy via Section 10 REST API.",
        urgency="Medium",
    )

    return [ins_1, ins_2, ins_3, ins_4, ins_5, ins_6, ins_7, ins_8]


def _dynamic_suggested_questions(df: pd.DataFrame, target_col: Optional[str] = None) -> List[str]:
    cols = list(df.columns)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in cols if c not in num_cols]
    lead_num = num_cols[0] if num_cols else (cols[0] if cols else "value")
    lead_cat = cat_cols[0] if cat_cols else None
    target = target_col or (cols[-1] if cols else "target")

    questions = [
        f"What are the most important drivers of {target}?",
        f"Write a SQL query to summarize {lead_num}" + (f" by {lead_cat}" if lead_cat else "") + ".",
        f"Build an executable Python model to predict {target}.",
        "Check missing values, outliers, and correlations in this dataset.",
    ]
    return questions


def _resolve_target(df: pd.DataFrame, target_col: Optional[str]) -> str:
    cols = list(df.columns)
    return target_col or (cols[-1] if cols else "target")


def answer_copilot_query(
    query: str,
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    history: Optional[List[Dict[str, str]]] = None,
) -> ChatAssistantResponse:
    """Answers user queries using real dataset statistics and conversation history when no external API key is active."""
    q_lower = query.lower().strip()
    cols = list(df.columns)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in cols if c not in num_cols]
    lead_num = num_cols[0] if num_cols else (cols[0] if cols else "value")
    lead_cat = cat_cols[0] if cat_cols else None
    target = _resolve_target(df, target_col)
    suggestions = _dynamic_suggested_questions(df, target)

    # Check prior user/assistant interaction for follow-up context
    prev_context = " ".join((h.get("content") or "") for h in (history or [])[-4:]).lower()
    is_followup = any(k in q_lower for k in ["explain", "more detail", "modify", "top 5", "top 10", "filter", "that", "previous", "why"])

    # 1. Missing values / Data quality query
    if any(k in q_lower for k in ["missing", "null", "clean", "quality", "outlier", "duplicate"]):
        missing_series = df.isna().sum()
        missing_cols = [(str(c), int(v)) for c, v in missing_series.items() if v > 0]
        dup_count = int(df.duplicated().sum())
        if missing_cols:
            missing_lines = "\n".join(
                f"• **{c}**: {v:,} missing ({round(v / max(len(df), 1) * 100, 2)}%)"
                for c, v in sorted(missing_cols, key=lambda x: x[1], reverse=True)[:8]
            )
        else:
            missing_lines = "• No missing values detected across any column."
        reply = (
            f"Data quality audit for '{df.attrs.get('name', 'Active Dataset')}' ({len(df):,} rows, {dup_count:,} duplicate rows):\n\n"
            f"{missing_lines}"
        )
        check_col = missing_cols[0][0] if missing_cols else lead_num
        sql = f'SELECT COUNT(*) AS total_rows, SUM(CASE WHEN "{check_col}" IS NULL THEN 1 ELSE 0 END) AS missing_{re.sub(r"[^a-zA-Z0-9_]", "_", check_col)}\nFROM dataset;'
        code = (
            "import pandas as pd\n\n"
            "missing_report = df.isna().sum()[df.isna().sum() > 0].sort_values(ascending=False)\n"
            "print('Duplicate rows:', df.duplicated().sum())\n"
            "print(missing_report)"
        )
        chart_data = None

    # 2. Correlation / Feature Importance / Drivers Query
    elif any(k in q_lower for k in ["important", "feature", "correlat", "driver", "impact"]):
        top_feats = [c for c in num_cols if c != target][:5] or num_cols[:5] or cols[:5]
        corr_lines: List[str] = []
        chart_items: List[Dict[str, Any]] = []
        if target in num_cols and len(num_cols) >= 2:
            corrs = df[num_cols].corr(numeric_only=True)[target].drop(labels=[target], errors="ignore").dropna()
            corrs_sorted = corrs.reindex(corrs.abs().sort_values(ascending=False).index)
            for feat, val in corrs_sorted.head(5).items():
                corr_lines.append(f"• **{feat}**: Pearson correlation with `{target}` = {val:+.3f}")
                chart_items.append({"feature": str(feat), "importance": round(abs(float(val)) * 100, 1)})
        if not corr_lines:
            for feat in top_feats:
                s = pd.to_numeric(df[feat], errors="coerce").dropna() if feat in df.columns else pd.Series(dtype=float)
                mean_txt = f"mean={clean_val(s.mean())}" if not s.empty else f"unique={df[feat].nunique()}"
                corr_lines.append(f"• **{feat}**: {mean_txt}")
                chart_items.append({"feature": str(feat), "importance": round(100.0 / max(len(top_feats), 1), 1)})

        reply = (
            f"Real statistical driver analysis for target `{target}` across {len(df):,} rows:\n\n"
            + "\n".join(corr_lines)
        )
        select_cols = ", ".join(f'"{c}"' for c in top_feats[:3])
        if lead_cat:
            sql = f'SELECT "{lead_cat}", COUNT(*) AS row_count, AVG("{lead_num}") AS avg_{re.sub(r"[^a-zA-Z0-9_]", "_", lead_num)}\nFROM dataset\nGROUP BY "{lead_cat}"\nORDER BY avg_{re.sub(r"[^a-zA-Z0-9_]", "_", lead_num)} DESC\nLIMIT 10;'
        else:
            sql = f'SELECT {select_cols}, "{target}"\nFROM dataset\nORDER BY "{lead_num}" DESC\nLIMIT 10;'
        code = (
            "import pandas as pd\nfrom sklearn.ensemble import RandomForestRegressor, RandomForestClassifier\n\n"
            f"target = '{target}'\n"
            "X = pd.get_dummies(df.drop(columns=[target]), drop_first=True).fillna(0)\n"
            "y = df[target]\n"
            "is_clf = y.dtype == 'object' or y.nunique() <= 15\n"
            "model = (RandomForestClassifier(n_estimators=100, random_state=42) if is_clf else RandomForestRegressor(n_estimators=100, random_state=42)).fit(X, y)\n"
            "imp = pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_}).sort_values('importance', ascending=False)\n"
            "print(imp.head(8))"
        )
        chart_data = {"type": "bar", "data": chart_items}

    # 3. Python / ML Model request
    elif any(k in q_lower for k in ["python", "model", "predict", "train", "sklearn", "scikit", "regression", "classif"]):
        reply = (
            f"Executable Python modeling pipeline tailored to `{target}` using your {len(cols)} dataset columns ({len(num_cols)} numeric, {len(cat_cols)} categorical)."
        )
        sql = f'SELECT * FROM dataset WHERE "{target}" IS NOT NULL LIMIT 25;'
        code = (
            "import pandas as pd\n"
            "from sklearn.model_selection import train_test_split\n"
            "from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor\n"
            "from sklearn.metrics import accuracy_score, r2_score\n\n"
            f"target = '{target}'\n"
            "X = pd.get_dummies(df.drop(columns=[target]), drop_first=True).fillna(0)\n"
            "y = df[target]\n"
            "X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)\n"
            "if y.dtype == 'object' or y.nunique() <= 15:\n"
            "    model = RandomForestClassifier(n_estimators=150, random_state=42).fit(X_train, y_train)\n"
            "    print('Test Accuracy:', round(accuracy_score(y_test, model.predict(X_test)), 4))\n"
            "else:\n"
            "    model = RandomForestRegressor(n_estimators=150, random_state=42).fit(X_train, y_train)\n"
            "    print('Test R2:', round(r2_score(y_test, model.predict(X_test)), 4))"
        )
        chart_data = None

    # 4. SQL / Top rows / Group by / Trend query
    elif any(k in q_lower for k in ["sql", "query", "select", "group", "top", "filter", "average", "sum", "count", "sales", "revenue", "trend"]):
        limit_n = 5 if "top 5" in q_lower else 10
        if lead_cat and lead_num:
            grouped = df.groupby(lead_cat, dropna=False)[lead_num].agg(["count", "mean", "sum"]).sort_values("mean", ascending=False).head(5)
            group_lines = "\n".join(
                f"• **{idx}**: count={int(row['count']):,}, mean={clean_val(row['mean'])}, sum={clean_val(row['sum'])}"
                for idx, row in grouped.iterrows()
            )
            reply = f"Live breakdown of `{lead_num}` grouped by `{lead_cat}`:\n\n{group_lines}"
            safe_num = re.sub(r"[^a-zA-Z0-9_]", "_", lead_num)
            sql = f'SELECT "{lead_cat}", COUNT(*) AS records, ROUND(AVG("{lead_num}"), 2) AS avg_{safe_num}, ROUND(SUM("{lead_num}"), 2) AS total_{safe_num}\nFROM dataset\nGROUP BY "{lead_cat}"\nORDER BY avg_{safe_num} DESC\nLIMIT {limit_n};'
            code = f"summary = df.groupby('{lead_cat}')['{lead_num}'].agg(['count', 'mean', 'sum']).sort_values('mean', ascending=False)\nprint(summary.head({limit_n}))"
        else:
            s = df[lead_num].dropna() if lead_num in df.columns else pd.Series(dtype=float)
            reply = (
                f"Summary for `{lead_num}` across {len(df):,} rows: "
                f"mean={clean_val(s.mean()) if not s.empty else 'N/A'}, "
                f"min={clean_val(s.min()) if not s.empty else 'N/A'}, "
                f"max={clean_val(s.max()) if not s.empty else 'N/A'}."
            )
            sql = f'SELECT * FROM dataset ORDER BY "{lead_num}" DESC LIMIT {limit_n};'
            code = f"print(df.sort_values('{lead_num}', ascending=False).head({limit_n}))"
        chart_data = None

    # 5. Categorical / Segment / Behavior query
    elif any(k in q_lower for k in ["customer", "behavior", "segment", "category", "distribution", "breakdown"]):
        if lead_cat:
            vc = df[lead_cat].astype(str).value_counts().head(5)
            lines = "\n".join(f"• **{k}**: {v:,} rows ({round(v / max(len(df), 1) * 100, 1)}%)" for k, v in vc.items())
            reply = f"Distribution of `{lead_cat}` across {len(df):,} records:\n\n{lines}"
            sql = f'SELECT "{lead_cat}", COUNT(*) AS count\nFROM dataset\nGROUP BY "{lead_cat}"\nORDER BY count DESC\nLIMIT 10;'
            code = f"print(df['{lead_cat}'].value_counts(dropna=False).head(10))"
            chart_data = {"type": "pie", "data": [{"name": str(k), "value": int(v)} for k, v in vc.items()]}
        else:
            reply = f"Dataset has {len(num_cols)} numeric columns ({', '.join(num_cols[:5])}) and no categorical columns."
            sql = "SELECT * FROM dataset LIMIT 10;"
            code = "print(df.describe().T)"
            chart_data = None

    # 6. Follow-up or General Dataset Overview
    else:
        num_count = len(num_cols)
        cat_count = len(cat_cols)
        s = pd.to_numeric(df[lead_num], errors="coerce").dropna() if lead_num in df.columns else pd.Series(dtype=float)
        followup_note = " (continuing from our previous step)" if (is_followup and prev_context) else ""
        reply = (
            f"Dataset overview for '{df.attrs.get('name', 'Active Dataset')}'{followup_note}:\n\n"
            f"• **Dimensions**: {len(df):,} rows × {len(cols)} columns ({num_count} numeric, {cat_count} categorical/text).\n"
            f"• **Columns**: {', '.join(str(c) for c in cols[:12])}{'...' if len(cols) > 12 else ''}\n"
            f"• **Lead Metric (`{lead_num}`)**: Mean = {clean_val(s.mean()) if not s.empty else 'N/A'}, Max = {clean_val(s.max()) if not s.empty else 'N/A'}.\n"
            f"• **Target Column**: `{target}`.\n\n"
            "Paste and test a Google Gemini or Apify API key above for full conversational AI reasoning, or ask me about correlations, missing values, SQL aggregations, or Python models."
        )
        sql = f"SELECT * FROM dataset LIMIT 10;"
        code = "import pandas as pd\nprint(df.info())\nprint(df.describe(include='all').T.head(10))"
        chart_data = None

    return ChatAssistantResponse(
        reply=reply,
        sql_query=sql,
        code_snippet=code,
        chart_data=chart_data,
        suggested_questions=suggestions,
        provider_used="offline-engine",
        model_used="DataPilot Heuristic Engine",
        key_source="none",
    )


def _build_dataset_context(df: pd.DataFrame, target_col: Optional[str]) -> str:
    cols = list(df.columns)
    num_cols = df.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = [c for c in cols if c not in num_cols]
    target = _resolve_target(df, target_col)

    col_meta: List[str] = []
    for c in cols[:25]:
        missing_n = int(df[c].isna().sum())
        col_meta.append(f"{c} ({df[c].dtype}, missing={missing_n})")

    stats_lines: List[str] = []
    for c in num_cols[:8]:
        s = df[c].dropna()
        if not s.empty:
            stats_lines.append(
                f"- {c}: mean={clean_val(s.mean())}, std={clean_val(s.std())}, min={clean_val(s.min())}, max={clean_val(s.max())}"
            )

    cat_lines: List[str] = []
    for c in cat_cols[:5]:
        top_vc = df[c].astype(str).value_counts().head(3).to_dict()
        cat_lines.append(f"- {c}: top={json.dumps(top_vc)}")

    corr_lines: List[str] = []
    if target in num_cols and len(num_cols) >= 2:
        corrs = df[num_cols].corr(numeric_only=True)[target].drop(labels=[target], errors="ignore").dropna()
        for feat, val in corrs.reindex(corrs.abs().sort_values(ascending=False).index).head(5).items():
            corr_lines.append(f"- {feat} vs {target}: r={val:+.3f}")

    sample_rows = df.head(3).to_dict(orient="records")
    return (
        f"Dataset: {df.attrs.get('name', 'Active Dataset')}\n"
        f"Shape: {len(df)} rows x {len(cols)} columns\n"
        f"Columns: {', '.join(col_meta)}\n"
        f"Suggested Target: {target}\n"
        f"Numeric Summary:\n" + ("\n".join(stats_lines) if stats_lines else "- No numeric columns") + "\n"
        + (f"Categorical Top Values:\n" + "\n".join(cat_lines) + "\n" if cat_lines else "")
        + (f"Top Correlations with {target}:\n" + "\n".join(corr_lines) + "\n" if corr_lines else "")
        + f"Sample Rows: {json.dumps(sample_rows, default=str)[:1200]}"
    )


def _coerce_optional_str(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, str):
        s = val.strip()
        return s or None
    return json.dumps(val)


def _extract_structured_llm_output(raw_text: str) -> Dict[str, Optional[str]]:
    text = (raw_text or "").strip()
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and parsed.get("reply"):
            return {
                "reply": str(parsed.get("reply")),
                "sql_query": _coerce_optional_str(parsed.get("sql_query")),
                "code_snippet": _coerce_optional_str(parsed.get("code_snippet")),
            }
    except Exception:
        pass

    json_block = re.search(r"```json\s*(\{.*?\})\s*```", text, flags=re.DOTALL | re.IGNORECASE)
    if json_block:
        try:
            parsed = json.loads(json_block.group(1))
            if isinstance(parsed, dict) and parsed.get("reply"):
                return {
                    "reply": str(parsed.get("reply")),
                    "sql_query": _coerce_optional_str(parsed.get("sql_query")),
                    "code_snippet": _coerce_optional_str(parsed.get("code_snippet")),
                }
        except Exception:
            pass

    sql_match = re.search(r"```sql\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    py_match = re.search(r"```(?:python|py)\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    clean_reply = re.sub(r"```(?:sql|python|py).*?```", "", text, flags=re.DOTALL | re.IGNORECASE).strip()
    return {
        "reply": clean_reply or text,
        "sql_query": sql_match.group(1).strip() if sql_match else None,
        "code_snippet": py_match.group(1).strip() if py_match else None,
    }


def _extract_apify_text(items: Any) -> str:
    if isinstance(items, list) and items:
        first = items[0]
        if isinstance(first, dict):
            for key in ("text", "response", "output", "answer", "result", "markdown", "content"):
                val = first.get(key)
                if isinstance(val, str) and val.strip():
                    return val
            candidates = first.get("candidates")
            if isinstance(candidates, list) and candidates:
                parts = ((candidates[0].get("content") or {}).get("parts") or [])
                joined = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
                if joined.strip():
                    return joined
            return json.dumps(first)
        if isinstance(first, str):
            return first
    if isinstance(items, dict):
        for key in ("text", "response", "output", "answer", "result"):
            val = items.get(key)
            if isinstance(val, str) and val.strip():
                return val
    return ""


_GEMINI_MODEL_CACHE: Dict[str, List[str]] = {}
_PREFERRED_GEMINI_ORDER = [
    "gemini-2.5-flash",
    "gemini-2.5-pro",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-1.5-flash",
    "gemini-1.5-pro",
]


def _sort_gemini_models(models: List[str]) -> List[str]:
    def _rank(name: str) -> tuple[int, int, int, str]:
        for idx, pref in enumerate(_PREFERRED_GEMINI_ORDER):
            if name == pref:
                return (idx, 0, 0, name)
            if name.startswith(pref + "-"):
                is_preview = 1 if any(tag in name for tag in ("preview", "exp", "latest")) else 0
                return (idx, 1, is_preview, name)
        is_preview = 1 if any(tag in name for tag in ("preview", "exp")) else 0
        return (len(_PREFERRED_GEMINI_ORDER), 0, is_preview, name)

    return sorted(dict.fromkeys(models), key=_rank)


async def detect_gemini_models(api_key: str, client: Optional[httpx.AsyncClient] = None) -> List[str]:
    """Queries Google Gemini's /v1beta/models endpoint to auto-detect text/chat generateContent models enabled for this API key."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return []
    cache_key = clean_key[-12:]
    if cache_key in _GEMINI_MODEL_CACHE:
        return _GEMINI_MODEL_CACHE[cache_key]

    skip_tokens = (
        "embedding",
        "imagen",
        "image",
        "veo",
        "aqa",
        "tts",
        "audio",
        "robotics",
        "computer-use",
        "deep-research",
        "live",
    )

    async def _fetch(c: httpx.AsyncClient) -> List[str]:
        resp = await c.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": clean_key, "pageSize": 100},
        )
        if resp.status_code != 200:
            return []
        raw_models = (resp.json() or {}).get("models") or []
        detected: List[str] = []
        for item in raw_models:
            if not isinstance(item, dict):
                continue
            methods = item.get("supportedGenerationMethods") or []
            raw_name = str(item.get("name") or "")
            short_name = raw_name.replace("models/", "", 1).strip()
            lower_name = short_name.lower()
            if (
                "generateContent" in methods
                and "gemini" in lower_name
                and not any(skip in lower_name for skip in skip_tokens)
            ):
                detected.append(short_name)
        return _sort_gemini_models(detected)

    try:
        if client is not None:
            models = await _fetch(client)
        else:
            async with httpx.AsyncClient(timeout=12.0) as new_client:
                models = await _fetch(new_client)
        if models:
            _GEMINI_MODEL_CACHE[cache_key] = models
        return models
    except Exception:
        return []


async def answer_copilot_query_with_llm(
    query: str,
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    api_key: Optional[str] = None,
    api_provider: str = "auto",
    api_model: Optional[str] = None,
    key_source: str = "none",
    history: Optional[List[Dict[str, str]]] = None,
) -> ChatAssistantResponse:
    """Routes Dataset Chat Assistant queries ONLY to Google Gemini or Apify when an API key is provided, with offline fallback."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return answer_copilot_query(query, df, target_col, history=history)

    provider = detect_provider_from_key(clean_key, api_provider)
    explicit_model = (api_model or "").strip()
    model = explicit_model or default_model_for_provider(provider)
    context_text = _build_dataset_context(df, target_col)
    suggestions = _dynamic_suggested_questions(df, target_col)

    system_prompt = (
        "You are DataPilot AI's Dataset Chat Assistant. Answer the user's question strictly grounded in the provided dataset schema, statistics, sample rows, and prior conversation turns. "
        "Respond ONLY with valid JSON containing keys: "
        '{"reply": string, "sql_query": string or null, "code_snippet": string or null}. '
        "Use table name `dataset` in SQL queries (SQLite-compatible SELECT syntax) and `df` in Python code snippets, using only actual column names from the dataset."
    )

    recent_history = [
        {"role": ("model" if h.get("role") == "assistant" else "user"), "content": str(h.get("content") or "").strip()}
        for h in (history or [])[-8:]
        if (h.get("content") or "").strip()
    ]

    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            if provider == "apify":
                history_text = "\n".join(f"{h['role'].upper()}: {h['content']}" for h in recent_history)
                full_prompt = (
                    f"{system_prompt}\n\n{context_text}\n\n"
                    + (f"Conversation History:\n{history_text}\n\n" if history_text else "")
                    + f"User Question: {query}"
                )
                actor_id = model.replace("/", "~")
                url = f"https://api.apify.com/v2/acts/{actor_id}/run-sync-get-dataset-items"
                resp = await client.post(
                    url,
                    params={"token": clean_key},
                    json={"prompt": full_prompt},
                )
                resp.raise_for_status()
                raw_text = _extract_apify_text(resp.json())
            else:
                detected = await detect_gemini_models(clean_key, client=client)
                candidate_models = (
                    [explicit_model] + [m for m in detected if m != explicit_model]
                    if explicit_model
                    else (detected or [model])
                )

                contents: List[Dict[str, Any]] = []
                for idx, turn in enumerate(recent_history):
                    turn_text = turn["content"]
                    if idx == 0 and turn["role"] == "user":
                        turn_text = f"{context_text}\n\n{turn_text}"
                    contents.append({"role": turn["role"], "parts": [{"text": turn_text}]})
                current_text = f"{context_text}\n\nUser Question: {query}" if not contents else f"Dataset Context Reminder:\n{context_text}\n\nUser Question: {query}"
                contents.append({"role": "user", "parts": [{"text": current_text}]})

                last_resp = None
                raw_text = ""
                for cand in candidate_models[:5]:
                    model = cand
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent"
                    resp = await client.post(
                        url,
                        params={"key": clean_key},
                        json={
                            "systemInstruction": {"parts": [{"text": system_prompt}]},
                            "contents": contents,
                            "generationConfig": {"temperature": 0.2},
                        },
                    )
                    last_resp = resp
                    if resp.status_code == 200:
                        data = resp.json()
                        candidates = data.get("candidates") or []
                        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
                        raw_text = "".join(str(p.get("text", "")) for p in parts)
                        break
                    if resp.status_code not in (429, 500, 503, 404):
                        resp.raise_for_status()
                else:
                    if last_resp is not None:
                        last_resp.raise_for_status()

        structured = _extract_structured_llm_output(raw_text)
        if not structured["reply"]:
            raise ValueError("Empty response received from LLM provider.")

        return ChatAssistantResponse(
            reply=structured["reply"] or "",
            sql_query=structured["sql_query"],
            code_snippet=structured["code_snippet"],
            chart_data=None,
            suggested_questions=suggestions,
            provider_used=provider,
            model_used=model,
            key_source=key_source,
        )
    except Exception as exc:
        fallback = answer_copilot_query(query, df, target_col, history=history)
        fallback.key_source = key_source
        fallback.notice = f"External {provider.upper()} call could not complete ({type(exc).__name__}); answered using built-in DataPilot offline engine."
        return fallback


async def test_copilot_api_key(
    api_key: Optional[str],
    api_provider: str = "auto",
    api_model: Optional[str] = None,
) -> TestApiKeyResponse:
    """Tests whether a pasted Google Gemini or Apify API key is valid and auto-detects available Gemini models."""
    clean_key = (api_key or "").strip()
    if not clean_key:
        return TestApiKeyResponse(
            valid=False,
            provider="none",
            model="",
            available_models=[],
            message="Please paste a Google Gemini (AIza...) or Apify (apify_api_...) API key first.",
        )

    provider = detect_provider_from_key(clean_key, api_provider)
    explicit_model = (api_model or "").strip()
    model = explicit_model or default_model_for_provider(provider)

    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            if provider == "apify":
                resp = await client.get(
                    "https://api.apify.com/v2/users/me",
                    params={"token": clean_key},
                )
                if resp.status_code == 200:
                    user_data = (resp.json() or {}).get("data") or {}
                    username = user_data.get("username") or user_data.get("email") or "Apify Account"
                    return TestApiKeyResponse(
                        valid=True,
                        provider="apify",
                        model=model,
                        available_models=[model],
                        message=f"Apify API key verified ({username}). Ready to run chat queries.",
                    )
                return TestApiKeyResponse(
                    valid=False,
                    provider="apify",
                    model=model,
                    available_models=[],
                    message=f"Apify key rejected (HTTP {resp.status_code}). Check your token.",
                )

            detected_models = await detect_gemini_models(clean_key, client=client)
            candidate_models = (
                [explicit_model] + [m for m in detected_models if m != explicit_model]
                if explicit_model
                else (detected_models or [model])
            )

            last_resp = None
            chosen_model = candidate_models[0]
            for cand in candidate_models[:6]:
                chosen_model = cand
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{cand}:generateContent"
                last_resp = await client.post(
                    url,
                    params={"key": clean_key},
                    json={
                        "contents": [{"role": "user", "parts": [{"text": "Reply with OK"}]}],
                        "generationConfig": {"maxOutputTokens": 8, "temperature": 0.0},
                    },
                )
                if last_resp.status_code == 200:
                    count_msg = f" · Auto-detected {len(detected_models)} Gemini model(s)" if detected_models else ""
                    return TestApiKeyResponse(
                        valid=True,
                        provider="gemini",
                        model=cand,
                        available_models=detected_models or [cand],
                        message=f"Google Gemini API key verified (using {cand}{count_msg}). Ready to run chat queries.",
                    )

            detail = ""
            if last_resp is not None:
                try:
                    detail = ((last_resp.json() or {}).get("error") or {}).get("message") or ""
                except Exception:
                    detail = ""
            status_code = last_resp.status_code if last_resp is not None else 400
            if status_code in (429, 503) and detected_models:
                return TestApiKeyResponse(
                    valid=True,
                    provider="gemini",
                    model=detected_models[0],
                    available_models=detected_models,
                    message=f"Google Gemini API key verified ({len(detected_models)} model(s) detected). Google returned temporary {status_code} demand/rate limit during test; automatic model failover is active.",
                )
            return TestApiKeyResponse(
                valid=False,
                provider="gemini",
                model=chosen_model,
                available_models=detected_models,
                message=f"Gemini key rejected (HTTP {status_code}){': ' + detail if detail else '.'}",
            )
    except Exception as exc:
        return TestApiKeyResponse(
            valid=False,
            provider=provider,
            model=model,
            available_models=[],
            message=f"Connection error while testing {provider.upper()} key: {type(exc).__name__}",
        )


def execute_dataset_sql(df: pd.DataFrame, sql_query: str) -> RunSqlResponse:
    """Executes a read-only SELECT/WITH SQL query against the active DataFrame via in-memory SQLite."""
    cleaned = (sql_query or "").strip().rstrip(";")
    if not cleaned:
        raise ValueError("SQL query cannot be empty.")

    upper = cleaned.upper()
    if not (upper.startswith("SELECT") or upper.startswith("WITH")):
        raise ValueError("Only read-only SELECT or WITH queries are permitted.")

    forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "ATTACH ", "DETACH ", "PRAGMA ", "CREATE ", "REPLACE ")
    if any(tok in upper for tok in forbidden):
        raise ValueError("Mutating or administrative SQL keywords are not permitted.")

    conn = sqlite3.connect(":memory:")
    try:
        df.to_sql("dataset", conn, index=False, if_exists="replace")
        cur = conn.cursor()
        cur.execute(cleaned)
        columns = [desc[0] for desc in (cur.description or [])]
        fetched = cur.fetchmany(26)
        truncated = len(fetched) > 25
        rows_raw = fetched[:25]
        rows = [
            {col: clean_val(val) if isinstance(val, (int, float)) else val for col, val in zip(columns, r)}
            for r in rows_raw
        ]
        return RunSqlResponse(
            columns=columns,
            rows=rows,
            row_count=len(rows),
            truncated=truncated,
        )
    finally:
        conn.close()

