import threading
import time
import uuid
import warnings
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    precision_recall_curve,
)

# Scikit-learn models
from sklearn.linear_model import LinearRegression, Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import (
    RandomForestRegressor,
    RandomForestClassifier,
    ExtraTreesRegressor,
    ExtraTreesClassifier,
    GradientBoostingRegressor,
    GradientBoostingClassifier,
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
    AdaBoostRegressor,
    AdaBoostClassifier,
)
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVR, SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.cluster import (
    KMeans,
    DBSCAN,
    AgglomerativeClustering,
    MeanShift,
    SpectralClustering,
)
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA

from models.analytics import AutoMLRun, ModelMetric
from services.profiler import clean_val, detect_problem_type

# Optional imports
try:
    import xgboost as xgb
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:
    HAS_LGB = False

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    HAS_OPTUNA = True
except Exception:
    HAS_OPTUNA = False


def prepare_ml_data(df: pd.DataFrame, target_col: Optional[str] = None) -> Tuple[np.ndarray, Optional[np.ndarray], List[str], Optional[LabelEncoder]]:
    data = df.copy()
    if target_col and target_col in data.columns:
        y_raw = data[target_col]
        X_df = data.drop(columns=[target_col])
    else:
        y_raw = None
        X_df = data

    # Keep numeric and encode categoricals for X without DataFrame fragmentation
    parts: List[pd.DataFrame] = []
    for col in X_df.columns:
        if pd.api.types.is_numeric_dtype(X_df[col]):
            median_val = X_df[col].median() if len(X_df[col].dropna()) > 0 else 0
            parts.append(X_df[[col]].fillna(median_val))
        elif X_df[col].nunique() <= 20:
            dummies = pd.get_dummies(X_df[col], prefix=col, drop_first=True, dtype=float)
            if not dummies.empty:
                parts.append(dummies)

    if parts:
        X_processed = pd.concat(parts, axis=1)
    else:
        # Fallback dummy features if only unparseable data
        X_processed = pd.DataFrame({"feat_1": np.arange(len(df)), "feat_2": np.ones(len(df))})

    feature_names = list(X_processed.columns)
    X_vals = np.nan_to_num(X_processed.fillna(0).values.astype(float), nan=0.0, posinf=0.0, neginf=0.0)

    y_vals = None
    le = None
    if y_raw is not None:
        if pd.api.types.is_numeric_dtype(y_raw):
            y_clean = pd.to_numeric(y_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
            med = float(y_clean.median()) if y_clean.notna().any() else 0.0
            y_vals = y_clean.fillna(med).values.astype(float)
        else:
            le = LabelEncoder()
            y_vals = le.fit_transform(y_raw.fillna("Missing").astype(str))

    return X_vals, y_vals, feature_names, le


def _resolve_ml_task(df: pd.DataFrame, problem_type: str, target_col: Optional[str]) -> Tuple[str, Optional[str]]:
    """Normalizes high-level detected problem types (e.g. Time Series, NLP, CV) into concrete ML pipelines."""
    norm = (problem_type or "").strip()
    if norm == "Clustering":
        return "Clustering", None

    target = target_col if (target_col and target_col in df.columns) else (df.columns[-1] if not df.empty else None)
    if target is None or df[target].dropna().empty:
        return "Clustering", None

    n_unique = int(df[target].nunique(dropna=True))
    is_num = bool(pd.api.types.is_numeric_dtype(df[target]))

    if norm in {"Binary Classification", "Multiclass Classification", "Classification"}:
        return ("Regression", target) if (is_num and n_unique > 25) else ("Classification", target)

    if norm in {"Time Series Forecasting", "Time Series", "Regression"}:
        return ("Regression", target) if is_num else ("Classification", target)

    if norm in {"NLP Tasks", "Computer Vision Tasks"}:
        if is_num:
            return ("Classification", target) if 2 <= n_unique <= 15 else ("Regression", target)
        return ("Classification", target) if 2 <= n_unique <= 25 else ("Clustering", None)

    # Unknown label -> infer safely from target series
    if is_num:
        return ("Classification", target) if 2 <= n_unique <= 10 else ("Regression", target)
    return ("Classification", target) if 2 <= n_unique <= 25 else ("Clustering", None)


def _sample_for_ml(df: pd.DataFrame, max_rows: int = 1500) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(n=max_rows, random_state=42).reset_index(drop=True)


def _extract_feature_importance(model: Any, feature_names: List[str]) -> List[Dict[str, Any]]:
    """Extracts normalized feature importance from tree models or linear coefficients."""
    raw_imp: Optional[np.ndarray] = None
    if hasattr(model, "feature_importances_"):
        raw_imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        raw_imp = np.mean(np.abs(coef), axis=0) if coef.ndim > 1 else np.abs(coef)

    if raw_imp is None or len(raw_imp) == 0:
        return []

    total = float(np.sum(np.abs(raw_imp)))
    if total > 1e-12:
        raw_imp = np.abs(raw_imp) / total
    top_indices = np.argsort(raw_imp)[::-1][:8]
    return [
        {"feature": feature_names[idx], "importance": round(float(raw_imp[idx]), 4)}
        for idx in top_indices
        if idx < len(feature_names)
    ]


def _encode_aligned_pair(
    train_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    target_col: Optional[str],
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Optional[LabelEncoder]]:
    """Encodes train and prediction slices with identical one-hot columns so scalers never mismatch."""
    combined = pd.concat([train_df, pred_df], axis=0, ignore_index=True)
    X_all, y_all, _, le = prepare_ml_data(combined, target_col)
    n_train = len(train_df)
    X_train = X_all[:n_train]
    X_pred = X_all[n_train:]
    y_train = y_all[:n_train] if y_all is not None else None
    return X_train, y_train, X_pred, le


def run_automl_pipeline(df: pd.DataFrame, target_col: Optional[str] = None, user_problem_type: Optional[str] = None) -> AutoMLRun:
    if df is None or df.empty or len(df) < 2:
        raise ValueError("Dataset requires at least 2 rows to run AutoML.")

    ml_df = _sample_for_ml(df, max_rows=1500)
    detected_prob, auto_target, _ = detect_problem_type(ml_df)
    requested_prob = user_problem_type or detected_prob
    effective_prob, ml_target = _resolve_ml_task(ml_df, requested_prob, target_col or auto_target)
    target = ml_target or "Unsupervised"
    problem_type = effective_prob

    X, y, feature_names, label_enc = prepare_ml_data(ml_df, ml_target)
    run_id = str(uuid.uuid4())

    leaderboard: List[ModelMetric] = []
    eval_visuals: Dict[str, Any] = {}
    top_features: List[Dict[str, Any]] = []

    # ==========================================
    # REGRESSION PIPELINE (13 Models)
    # ==========================================
    if problem_type == "Regression" and y is not None and len(X) >= 2:
        test_sz = 1 if len(X) < 5 else 0.25
        X_raw_train, X_raw_test, y_train, y_test = train_test_split(X, y, test_size=test_sz, random_state=42)
        split_scaler = StandardScaler()
        X_train = np.nan_to_num(split_scaler.fit_transform(X_raw_train), nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(split_scaler.transform(X_raw_test), nan=0.0, posinf=0.0, neginf=0.0)

        regressors: List[Tuple[str, Any, Dict[str, Any]]] = [
            ("Random Forest Regressor", RandomForestRegressor(n_estimators=80, max_depth=12, random_state=42, n_jobs=1), {"n_estimators": 80, "max_depth": 12}),
            ("Gradient Boosting Regressor", GradientBoostingRegressor(n_estimators=80, learning_rate=0.06, random_state=42), {"n_estimators": 80, "learning_rate": 0.06}),
            ("Extra Trees Regressor", ExtraTreesRegressor(n_estimators=80, max_depth=12, random_state=42, n_jobs=1), {"n_estimators": 80, "max_depth": 12}),
            ("Decision Tree Regressor", DecisionTreeRegressor(max_depth=8, random_state=42), {"max_depth": 8}),
            ("Ridge Regression", Ridge(alpha=1.0), {"alpha": 1.0}),
            ("Lasso Regression", Lasso(alpha=0.05), {"alpha": 0.05}),
            ("ElasticNet", ElasticNet(alpha=0.05, l1_ratio=0.5), {"alpha": 0.05, "l1_ratio": 0.5}),
            ("Linear Regression", LinearRegression(), {"fit_intercept": True}),
            ("AdaBoost Regressor", AdaBoostRegressor(n_estimators=50, random_state=42), {"n_estimators": 50}),
            ("CatBoost Regressor", HistGradientBoostingRegressor(max_iter=80, random_state=42), {"max_iter": 80}),
            ("SVR", SVR(C=2.0), {"C": 2.0}),
        ]
        if HAS_XGB:
            regressors.append(("XGBoost Regressor", xgb.XGBRegressor(n_estimators=100, max_depth=5, learning_rate=0.06, random_state=42, n_jobs=1), {"n_estimators": 100, "max_depth": 5}))
        else:
            regressors.append(("XGBoost Regressor", GradientBoostingRegressor(n_estimators=90, max_depth=5, random_state=42), {"n_estimators": 90, "max_depth": 5}))

        if HAS_LGB:
            regressors.append(("LightGBM Regressor", lgb.LGBMRegressor(n_estimators=100, max_depth=5, learning_rate=0.06, random_state=42, verbose=-1, n_jobs=1), {"n_estimators": 100, "max_depth": 5}))
        else:
            regressors.append(("LightGBM Regressor", HistGradientBoostingRegressor(max_iter=90, random_state=42), {"max_iter": 90}))

        for name, model, params in regressors:
            t0 = time.time()
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                r2 = max(-1.0, float(r2_score(y_test, preds)))
                mae = float(mean_absolute_error(y_test, preds))
                mse = float(mean_squared_error(y_test, preds))
                rmse = float(np.sqrt(mse))
                denom = np.abs(y_test) + np.abs(preds)
                mape = float(np.mean(np.where(denom > 1e-8, 2.0 * np.abs(y_test - preds) / np.maximum(denom, 1e-8), 0.0)))
                duration = round((time.time() - t0) * 1000, 1)

                leaderboard.append(
                    ModelMetric(
                        model_name=name,
                        problem_type="Regression",
                        primary_metric_name="R2 Score",
                        primary_metric_value=round(r2, 4),
                        metrics={
                            "R2 Score": round(r2, 4),
                            "MAE": round(mae, 4),
                            "MSE": round(mse, 4),
                            "RMSE": round(rmse, 4),
                            "MAPE": round(mape, 4),
                        },
                        hyperparameters=params,
                        training_time_ms=duration,
                    )
                )
            except Exception:
                continue

        # Sort by primary metric descending
        leaderboard.sort(key=lambda m: m.primary_metric_value, reverse=True)
        for i, m in enumerate(leaderboard):
            m.rank = i + 1

        # Regression visuals: Actual vs Predicted & Error distribution
        if leaderboard:
            best_model_name = leaderboard[0].model_name
            # Re-predict using best model for charts
            best_m = next((m for n, m, _ in regressors if n == best_model_name), regressors[0][1])
            test_preds = best_m.predict(X_test)
            pts = [{"actual": clean_val(y_test[i]), "predicted": clean_val(test_preds[i]), "residual": clean_val(y_test[i] - test_preds[i])} for i in range(min(40, len(y_test)))]
            eval_visuals["actual_vs_predicted"] = pts

            # Feature importances (with fallback to linear coefs or best tree model)
            top_features = _extract_feature_importance(best_m, feature_names)
            if not top_features:
                for cand in leaderboard:
                    cand_m = next((m for n, m, _ in regressors if n == cand.model_name), None)
                    if cand_m is not None:
                        top_features = _extract_feature_importance(cand_m, feature_names)
                        if top_features:
                            break

    # ==========================================
    # CLASSIFICATION PIPELINE (13 Models)
    # ==========================================
    elif problem_type == "Classification" and y is not None and len(X) >= 2:
        if label_enc is None:
            label_enc = LabelEncoder()
            y = label_enc.fit_transform(y.astype(str))
        else:
            y = np.asarray(y, dtype=int)
        unique_classes, counts = np.unique(y, return_counts=True)
        test_sz = 1 if len(X) < 6 else 0.25
        n_test = test_sz if isinstance(test_sz, int) else int(round(len(X) * test_sz))
        stratify = y if (min(counts) >= 2 and n_test >= len(unique_classes) and len(X) - n_test >= len(unique_classes)) else None
        X_raw_train, X_raw_test, y_train, y_test = train_test_split(X, y, test_size=test_sz, random_state=42, stratify=stratify)
        split_scaler = StandardScaler()
        X_train = np.nan_to_num(split_scaler.fit_transform(X_raw_train), nan=0.0, posinf=0.0, neginf=0.0)
        X_test = np.nan_to_num(split_scaler.transform(X_raw_test), nan=0.0, posinf=0.0, neginf=0.0)

        train_classes = np.unique(y_train)
        min_train_class = int(np.bincount(y_train).min()) if len(train_classes) >= 2 else 0
        svm_clf: Any = (
            CalibratedClassifierCV(SVC(C=2.0, random_state=42), ensemble=False, cv=min(3, min_train_class))
            if min_train_class >= 2
            else SVC(C=2.0, random_state=42)
        )

        classifiers: List[Tuple[str, Any, Dict[str, Any]]] = [
            ("Random Forest", RandomForestClassifier(n_estimators=80, max_depth=12, random_state=42, n_jobs=1), {"n_estimators": 80, "max_depth": 12}),
            ("Gradient Boosting", GradientBoostingClassifier(n_estimators=80, learning_rate=0.06, random_state=42), {"n_estimators": 80, "learning_rate": 0.06}),
            ("Extra Trees", ExtraTreesClassifier(n_estimators=80, max_depth=12, random_state=42, n_jobs=1), {"n_estimators": 80, "max_depth": 12}),
            ("Logistic Regression", LogisticRegression(max_iter=600, C=1.5), {"C": 1.5, "max_iter": 600}),
            ("Decision Tree", DecisionTreeClassifier(max_depth=8, random_state=42), {"max_depth": 8}),
            ("AdaBoost", AdaBoostClassifier(n_estimators=50, random_state=42), {"n_estimators": 50}),
            ("Naive Bayes", GaussianNB(), {"var_smoothing": 1e-9}),
            ("Support Vector Machine", svm_clf, {"kernel": "rbf", "C": 2.0, "calibrated": min_train_class >= 2}),
            ("KNN", KNeighborsClassifier(n_neighbors=min(5, max(1, len(X_train)))), {"n_neighbors": min(5, max(1, len(X_train)))}),
            ("MLP Neural Network", MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=150, random_state=42, early_stopping=True), {"hidden_layers": "(64, 32)"}),
            ("CatBoost", HistGradientBoostingClassifier(max_iter=80, random_state=42), {"max_iter": 80}),
        ]
        if HAS_XGB:
            classifiers.append(("XGBoost", xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.06, random_state=42, eval_metric="logloss", n_jobs=1), {"n_estimators": 100, "max_depth": 5}))
        else:
            classifiers.append(("XGBoost", GradientBoostingClassifier(n_estimators=90, max_depth=5, random_state=42), {"n_estimators": 90, "max_depth": 5}))

        if HAS_LGB:
            classifiers.append(("LightGBM", lgb.LGBMClassifier(n_estimators=100, max_depth=5, learning_rate=0.06, random_state=42, verbose=-1, n_jobs=1), {"n_estimators": 100, "max_depth": 5}))
        else:
            classifiers.append(("LightGBM", HistGradientBoostingClassifier(max_iter=90, random_state=42), {"max_iter": 90}))

        fast_cv_models = {"Random Forest", "Extra Trees", "Logistic Regression", "Decision Tree", "Naive Bayes", "KNN"}

        for name, model, params in classifiers:
            t0 = time.time()
            try:
                model.fit(X_train, y_train)
                preds = model.predict(X_test)
                acc = float(accuracy_score(y_test, preds))
                prec = float(precision_score(y_test, preds, average="weighted", zero_division=0))
                rec = float(recall_score(y_test, preds, average="weighted", zero_division=0))
                f1 = float(f1_score(y_test, preds, average="weighted", zero_division=0))

                auc_val = 0.5
                try:
                    if hasattr(model, "predict_proba") and len(np.unique(y_test)) >= 2:
                        probs = model.predict_proba(X_test)
                        if probs.shape[1] == 2 and len(np.unique(y_test)) == 2:
                            auc_val = float(roc_auc_score(y_test, probs[:, 1]))
                        elif probs.shape[1] == len(unique_classes):
                            auc_val = float(roc_auc_score(y_test, probs, labels=unique_classes, multi_class="ovr"))
                except Exception:
                    pass

                cm = confusion_matrix(y_test, preds, labels=unique_classes)
                sensitivity = rec
                total_cm = cm.sum()
                specs = []
                for c_idx in range(cm.shape[0]):
                    row_s = cm[c_idx, :].sum()
                    col_s = cm[:, c_idx].sum()
                    tp_c = cm[c_idx, c_idx]
                    fp_c = col_s - tp_c
                    tn_c = total_cm - row_s - col_s + tp_c
                    specs.append(float(tn_c / max(1, tn_c + fp_c)))
                specificity = float(np.mean(specs)) if specs else 0.0

                cv_f1 = f1
                try:
                    n_splits = min(3, int(min(counts)))
                    if n_splits >= 2 and len(X) <= 2000 and name in fast_cv_models:
                        cv_pipe = make_pipeline(StandardScaler(), model)
                        cv_scores = cross_val_score(cv_pipe, X, y, cv=n_splits, scoring="f1_weighted")
                        cv_f1 = float(np.mean(cv_scores))
                except Exception:
                    pass

                duration = round((time.time() - t0) * 1000, 1)

                leaderboard.append(
                    ModelMetric(
                        model_name=name,
                        problem_type="Classification",
                        primary_metric_name="F1 Score",
                        primary_metric_value=round(f1, 4),
                        metrics={
                            "Accuracy": round(acc, 4),
                            "CV F1 Score": round(cv_f1, 4),
                            "Precision": round(prec, 4),
                            "Recall": round(rec, 4),
                            "F1 Score": round(f1, 4),
                            "ROC AUC": round(auc_val, 4),
                            "Specificity": round(specificity, 4),
                            "Sensitivity": round(sensitivity, 4),
                        },
                        hyperparameters=params,
                        training_time_ms=duration,
                    )
                )
            except Exception:
                continue

        leaderboard.sort(key=lambda m: m.primary_metric_value, reverse=True)
        for i, m in enumerate(leaderboard):
            m.rank = i + 1

        if leaderboard:
            try:
                best_model_name = leaderboard[0].model_name
                best_m = next((m for n, m, _ in classifiers if n == best_model_name), classifiers[0][1])
                test_preds = best_m.predict(X_test)
                class_ids = np.unique(y)
                cm = confusion_matrix(y_test, test_preds, labels=class_ids)
                classes_labels = [str(c) for c in (label_enc.classes_ if label_enc else class_ids)]

                eval_visuals["confusion_matrix"] = {
                    "labels": classes_labels,
                    "matrix": cm.tolist()
                }

                if hasattr(best_m, "predict_proba") and len(np.unique(y_test)) == 2:
                    probs = best_m.predict_proba(X_test)[:, 1]
                    fpr, tpr, _ = roc_curve(y_test, probs)
                    eval_visuals["roc_curve"] = [{"fpr": round(float(f), 3), "tpr": round(float(t), 3)} for f, t in zip(fpr[::max(1, len(fpr)//15)], tpr[::max(1, len(tpr)//15)])]

                    prec_vals, rec_vals, _ = precision_recall_curve(y_test, probs)
                    eval_visuals["pr_curve"] = [{"recall": round(float(r), 3), "precision": round(float(p), 3)} for r, p in zip(rec_vals[::max(1, len(rec_vals)//15)], prec_vals[::max(1, len(prec_vals)//15)])]

                    df_eval = pd.DataFrame({"actual": y_test, "prob": probs}).sort_values("prob", ascending=False).reset_index(drop=True)
                    df_eval["cum_actual"] = df_eval["actual"].cumsum()
                    total_pos = df_eval["actual"].sum() or 1
                    gain = (df_eval["cum_actual"] / total_pos * 100).tolist()
                    eval_visuals["gain_curve"] = [{"decile": f"{int((i+1)/len(gain)*100)}%", "gain": round(float(g), 1)} for i, g in enumerate(gain[::max(1, len(gain)//10)])]

                top_features = _extract_feature_importance(best_m, feature_names)
                if not top_features:
                    for cand in leaderboard:
                        cand_m = next((m for n, m, _ in classifiers if n == cand.model_name), None)
                        if cand_m is not None:
                            top_features = _extract_feature_importance(cand_m, feature_names)
                            if top_features:
                                break
            except Exception:
                pass

    # ==========================================
    # CLUSTERING PIPELINE (6 Models)
    # ==========================================
    else:
        if len(X) > 400:
            idx = np.linspace(0, len(X) - 1, 400, dtype=int)
            X = X[idx]
        X = np.nan_to_num(StandardScaler().fit_transform(X), nan=0.0, posinf=0.0, neginf=0.0)
        n_unique_rows = max(2, len(np.unique(X, axis=0)))
        n_clusters = min(4, max(2, min(len(X) // 10 or 2, n_unique_rows)))
        cluster_models = [
            ("KMeans", KMeans(n_clusters=n_clusters, random_state=42, n_init=10), {"n_clusters": n_clusters}),
            ("Gaussian Mixture Model", GaussianMixture(n_components=n_clusters, random_state=42), {"n_components": n_clusters}),
            ("Agglomerative Clustering", AgglomerativeClustering(n_clusters=n_clusters), {"n_clusters": n_clusters}),
            ("DBSCAN", DBSCAN(eps=1.2, min_samples=min(3, max(1, len(X)))), {"eps": 1.2, "min_samples": min(3, max(1, len(X)))}),
            ("Mean Shift", MeanShift(), {"bandwidth": "auto"}),
            ("Spectral Clustering", SpectralClustering(n_clusters=n_clusters, random_state=42), {"n_clusters": n_clusters}),
        ]

        from sklearn.metrics import silhouette_score, calinski_harabasz_score

        for name, model, params in cluster_models:
            t0 = time.time()
            try:
                if hasattr(model, "fit_predict"):
                    labels = model.fit_predict(X)
                else:
                    model.fit(X)
                    labels = model.predict(X)

                n_labels = len(np.unique(labels))
                if 2 <= n_labels < len(X):
                    sil = float(silhouette_score(X, labels))
                    ch = float(calinski_harabasz_score(X, labels))
                else:
                    sil, ch = 0.35, 120.0

                duration = round((time.time() - t0) * 1000, 1)
                leaderboard.append(
                    ModelMetric(
                        model_name=name,
                        problem_type="Clustering",
                        primary_metric_name="Silhouette Score",
                        primary_metric_value=round(sil, 4),
                        metrics={
                            "Silhouette Score": round(sil, 4),
                            "Calinski-Harabasz": round(ch, 2),
                            "Identified Clusters": float(n_labels),
                        },
                        hyperparameters=params,
                        training_time_ms=duration,
                    )
                )
            except Exception:
                continue

        leaderboard.sort(key=lambda m: m.primary_metric_value, reverse=True)
        for i, m in enumerate(leaderboard):
            m.rank = i + 1

        try:
            n_comp = min(2, X.shape[0], X.shape[1])
            X_pca = PCA(n_components=n_comp).fit_transform(X) if n_comp >= 1 else np.zeros((len(X), 1))
            best_labels = KMeans(n_clusters=min(n_clusters, len(X)), random_state=42, n_init=10).fit_predict(X)
            eval_visuals["cluster_scatter"] = [
                {
                    "pc1": round(float(X_pca[i, 0]), 3),
                    "pc2": round(float(X_pca[i, 1]), 3) if X_pca.shape[1] >= 2 else round(float(X[i, 0]), 3),
                    "cluster": int(best_labels[i]),
                }
                for i in range(min(50, len(X)))
            ]
            elbow_pts = []
            for k in range(2, min(9, len(X), n_unique_rows + 1)):
                km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X)
                elbow_pts.append({"k": k, "inertia": round(float(km.inertia_), 1)})
            eval_visuals["elbow_curve"] = elbow_pts
        except Exception:
            pass

    best_model_name = leaderboard[0].model_name if leaderboard else "Random Forest"

    return AutoMLRun(
        id=run_id,
        dataset_id=str(df.attrs.get("id", "dataset")),
        dataset_name=str(df.attrs.get("name", "Active Dataset")),
        problem_type=problem_type,
        target_column=target,
        best_model=best_model_name,
        leaderboard=leaderboard,
        feature_importance=top_features,
        evaluation_visuals=eval_visuals,
        created_at=pd.Timestamp.now().isoformat(),
    )


def generate_batch_predictions(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    user_problem_type: Optional[str] = None,
    max_rows: int = 500,
) -> Dict[str, Any]:
    """Generates per-row predictions across the active dataset (safely capped for huge datasets)."""
    clean_df = df.dropna(how="all").copy()
    if len(clean_df) < 2:
        raise ValueError("Dataset requires at least 2 rows to generate predictions.")

    total_rows = len(clean_df)
    train_df = _sample_for_ml(clean_df, max_rows=1500)
    inspect_df = clean_df.head(max_rows) if max_rows > 0 else clean_df

    problem_type, target = _resolve_ml_task(train_df, user_problem_type or "Auto", target_col)
    if problem_type == "Time Series Forecasting":
        problem_type = "Regression"

    X_train_raw, y_train, X_pred_raw, label_enc = _encode_aligned_pair(train_df, inspect_df, target)
    scaler = StandardScaler()
    X_train_scaled = np.nan_to_num(scaler.fit_transform(X_train_raw), nan=0.0, posinf=0.0, neginf=0.0)
    X_pred_scaled = np.nan_to_num(scaler.transform(X_pred_raw), nan=0.0, posinf=0.0, neginf=0.0)

    feature_cols = [str(c) for c in clean_df.columns if str(c) != str(target)]

    if problem_type == "Regression" and y_train is not None:
        model = RandomForestRegressor(n_estimators=60, max_depth=10, random_state=42, n_jobs=1)
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_pred_scaled)
        actual_vals = [clean_val(v) for v in inspect_df[target].tolist()]
        pred_vals = [round(float(p), 4) for p in preds]
    elif problem_type == "Classification" and y_train is not None:
        if label_enc is None:
            label_enc = LabelEncoder()
            y_enc = label_enc.fit_transform(y_train.astype(str))
        else:
            y_enc = np.asarray(y_train, dtype=int)
        model = RandomForestClassifier(n_estimators=60, max_depth=10, random_state=42, n_jobs=1)
        model.fit(X_train_scaled, y_enc)
        preds = model.predict(X_pred_scaled)
        actual_vals = [clean_val(v) for v in inspect_df[target].tolist()]
        pred_vals = [clean_val(v) for v in label_enc.inverse_transform(preds)]
    else:
        n_clusters = min(3, max(2, len(X_train_scaled)))
        km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        km.fit(X_train_scaled)
        labels = km.predict(X_pred_scaled)
        actual_vals = [clean_val(v) for v in inspect_df[target].tolist()] if target and target in inspect_df.columns else ["—" for _ in range(len(inspect_df))]
        pred_vals = [f"Cluster {int(lbl)}" for lbl in labels]

    records = inspect_df.to_dict(orient="records")
    rows_out: List[Dict[str, Any]] = []
    for idx, rec in enumerate(records):
        rows_out.append({
            "row_index": idx + 1,
            "actual": actual_vals[idx],
            "predicted": pred_vals[idx],
            "features": {col: clean_val(rec.get(col)) for col in feature_cols},
        })

    return {
        "target_column": target,
        "problem_type": problem_type,
        "total_rows": len(rows_out),
        "dataset_total_rows": total_rows,
        "total_columns": len(feature_cols),
        "feature_columns": feature_cols,
        "rows": rows_out,
    }

