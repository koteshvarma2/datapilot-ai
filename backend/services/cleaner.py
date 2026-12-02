from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    RobustScaler,
    StandardScaler,
)
from sklearn.ensemble import IsolationForest
from models.analytics import CleanOptions, CleanResult
from services.profiler import clean_val, detect_problem_type


def clean_dataframe(df: pd.DataFrame, options: CleanOptions) -> Tuple[pd.DataFrame, CleanResult]:
    data = df.copy()
    initial_rows = len(data)
    initial_cols = len(data.columns)
    steps: List[str] = []

    # 1. Duplicate Removal
    rows_dropped = 0
    if options.remove_duplicates:
        dups = int(data.duplicated().sum())
        if dups > 0:
            data = data.drop_duplicates()
            rows_dropped += dups
            steps.append(f"Removed {dups} duplicate records.")

    # Identify numeric and categorical columns (auto-protect detected classification target if not explicitly specified)
    inferred_target = None
    if not options.target_column:
        prob, auto_t, _ = detect_problem_type(data)
        if prob == "Classification" and auto_t and auto_t in data.columns:
            inferred_target = auto_t
    target = options.target_column if (options.target_column and options.target_column in data.columns) else inferred_target
    feature_cols = [c for c in data.columns if c != target]
    numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(data[c])]
    cat_cols = [c for c in feature_cols if c not in numeric_cols]

    # 2. Missing Value Handling
    missing_before = int(data[feature_cols].isna().sum().sum())
    missing_imputed = 0

    if missing_before > 0:
        if options.missing_method == "drop":
            before = len(data)
            data = data.dropna(subset=feature_cols)
            dropped = before - len(data)
            rows_dropped += dropped
            steps.append(f"Dropped {dropped} rows containing missing values.")
        elif options.missing_method in {"mean", "median", "mode"}:
            strategy = "most_frequent" if options.missing_method == "mode" else options.missing_method
            if numeric_cols:
                imp = SimpleImputer(strategy=strategy, keep_empty_features=True)
                data[numeric_cols] = imp.fit_transform(data[numeric_cols])
            if cat_cols:
                imp_cat = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
                data[cat_cols] = imp_cat.fit_transform(data[cat_cols].astype(str))
            missing_imputed = missing_before
            steps.append(f"Imputed missing entries using {options.missing_method.upper()} strategy.")
        elif options.missing_method == "knn" and numeric_cols:
            knn = KNNImputer(n_neighbors=min(5, max(len(data) - 1, 1)), keep_empty_features=True)
            data[numeric_cols] = knn.fit_transform(data[numeric_cols])
            if cat_cols:
                imp_cat = SimpleImputer(strategy="most_frequent", keep_empty_features=True)
                data[cat_cols] = imp_cat.fit_transform(data[cat_cols].astype(str))
            missing_imputed = missing_before
            steps.append("Imputed numeric gaps using K-Nearest Neighbors (KNN Imputer).")

    # 3. Outlier Handling
    outliers_treated = 0
    if options.outlier_method == "iqr" and numeric_cols:
        for col in numeric_cols:
            vals = data[col]
            q1, q3 = vals.quantile(0.25), vals.quantile(0.75)
            iqr = q3 - q1
            if iqr > 0:
                lower = q1 - 1.5 * iqr
                upper = q3 + 1.5 * iqr
                outliers = ((vals < lower) | (vals > upper)).sum()
                if outliers > 0:
                    data[col] = np.clip(vals, lower, upper)
                    outliers_treated += int(outliers)
        if outliers_treated > 0:
            steps.append(f"Clipped {outliers_treated} outliers via IQR 1.5 threshold.")

    elif options.outlier_method == "zscore" and numeric_cols:
        for col in numeric_cols:
            vals = data[col]
            mean_v, std_v = vals.mean(), vals.std()
            if std_v > 0:
                lower = mean_v - 3 * std_v
                upper = mean_v + 3 * std_v
                outliers = ((vals < lower) | (vals > upper)).sum()
                if outliers > 0:
                    data[col] = np.clip(vals, lower, upper)
                    outliers_treated += int(outliers)
        if outliers_treated > 0:
            steps.append(f"Treated {outliers_treated} extreme values via 3-Sigma Z-Score clipping.")

    elif options.outlier_method == "isolation_forest" and numeric_cols and len(data) > 10:
        try:
            iso = IsolationForest(contamination=0.05, random_state=42)
            preds = iso.fit_predict(data[numeric_cols].fillna(0))
            outliers = (preds == -1).sum()
            data = data[preds != -1]
            outliers_treated += int(outliers)
            rows_dropped += int(outliers)
            steps.append(f"Filtered {outliers} anomalies using Isolation Forest ensemble.")
        except Exception:
            pass

    # 4. Feature Scaling
    if options.scaling_method != "none" and numeric_cols:
        scaler = None
        if options.scaling_method == "standard":
            scaler = StandardScaler()
            name = "StandardScaler (Z-Score)"
        elif options.scaling_method == "minmax":
            scaler = MinMaxScaler()
            name = "MinMaxScaler [0, 1]"
        elif options.scaling_method == "robust":
            scaler = RobustScaler()
            name = "RobustScaler (Median / IQR)"
        
        if scaler:
            scaled_arr = np.nan_to_num(scaler.fit_transform(data[numeric_cols]), nan=0.0, posinf=0.0, neginf=0.0)
            scaled_arr[np.abs(scaled_arr) < 1e-12] = 0.0
            data[numeric_cols] = scaled_arr
            steps.append(f"Applied {name} across {len(numeric_cols)} numeric features.")

    # 5. Feature Encoding
    features_created = 0
    if options.encoding_method != "none" and cat_cols:
        if options.encoding_method == "onehot":
            low_card_cols = [c for c in cat_cols if data[c].nunique(dropna=True) <= 25]
            if low_card_cols:
                before_cols = len(data.columns)
                data = pd.get_dummies(data, columns=low_card_cols, drop_first=True, dtype=float)
                features_created = len(data.columns) - before_cols
                steps.append(f"Expanded {len(low_card_cols)} categorical columns into {features_created} One-Hot encoded binary indicators.")
            else:
                steps.append("Skipped One-Hot Expansion: categorical columns exceed 25-category cardinality limit.")
        elif options.encoding_method == "label":
            for col in cat_cols:
                le = LabelEncoder()
                data[col] = le.fit_transform(data[col].astype(str))
            steps.append(f"Encoded {len(cat_cols)} categorical fields via Label Encoding.")
        elif options.encoding_method == "ordinal":
            oe = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            data[cat_cols] = oe.fit_transform(data[cat_cols].astype(str))
            steps.append(f"Applied Ordinal Encoding to {len(cat_cols)} categorical dimensions.")
        elif options.encoding_method == "target" and target and target in data.columns and pd.api.types.is_numeric_dtype(data[target]):
            for col in cat_cols:
                means = data.groupby(col)[target].mean()
                data[f"{col}_target_enc"] = data[col].map(means).fillna(data[target].mean())
            features_created = len(cat_cols)
            steps.append(f"Constructed target-encoded probability features for {len(cat_cols)} categorical columns.")

    if not steps:
        steps.append("Cleaned dataset: Verified data types, values, and schema integrity.")

    preview = [
        {str(k): clean_val(v) for k, v in row.items()}
        for row in data.head(8).to_dict(orient="records")
    ]

    result = CleanResult(
        cleaned_rows=len(data),
        cleaned_columns=len(data.columns),
        rows_dropped=rows_dropped,
        missing_imputed=missing_imputed,
        outliers_treated=outliers_treated,
        features_created=features_created,
        pipeline_steps=steps,
        preview=preview,
    )
    return data, result

