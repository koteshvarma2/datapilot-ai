import hashlib
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from services.automl_engine import _resolve_ml_task
from services.profiler import clean_val, detect_problem_type

try:
    torch.set_num_threads(1)
except RuntimeError:
    pass


# ---------------------------------------------------------------------------
# PyTorch Tabular Deep Learning Architectures
# ---------------------------------------------------------------------------

class TabularMLP(nn.Module):
    """Multi-Layer Perceptron with LayerNorm, GELU activations, and Dropout for tabular data."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        h2 = max(16, hidden_dim // 2)
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, h2),
            nn.LayerNorm(h2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(h2, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _TabularResidualBlock(nn.Module):
    """Pre-norm residual block adapted for tabular representations."""

    def __init__(self, width: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.block(x)


class TabularResNet(nn.Module):
    """Residual Tabular Network with input projection and dual residual skip blocks."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.15) -> None:
        super().__init__()
        self.input_proj = nn.Linear(in_dim, hidden_dim)
        self.res_block1 = _TabularResidualBlock(hidden_dim, dropout=dropout)
        self.res_block2 = _TabularResidualBlock(hidden_dim, dropout=dropout)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.input_proj(x)
        h = self.res_block1(h)
        h = self.res_block2(h)
        return self.head(h)


class TabularAutoencoder(nn.Module):
    """Symmetric Tabular Autoencoder for unsupervised reconstruction & anomaly scoring."""

    def __init__(self, in_dim: int, hidden_dim: int) -> None:
        super().__init__()
        enc_dim = max(8, hidden_dim)
        latent_dim = max(2 if in_dim >= 3 else 1, min(16, max(2, in_dim // 2)))
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.SiLU(),
            nn.Linear(enc_dim, latent_dim),
            nn.SiLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, enc_dim),
            nn.LayerNorm(enc_dim),
            nn.SiLU(),
            nn.Linear(enc_dim, in_dim),
        )
        self.latent_dim = latent_dim

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return recon, z


# ---------------------------------------------------------------------------
# Per-Dataset Cache (Response Payload + Trained Artifacts for Live Inference)
# ---------------------------------------------------------------------------

_DEEP_LEARNING_CACHE: Dict[str, Dict[str, Any]] = {}
_TRAINED_ARTIFACTS_CACHE: Dict[str, Dict[str, Any]] = {}
_DL_LOCK = threading.Lock()


def _set_deterministic_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def _describe_model_layers(model: nn.Module) -> List[Dict[str, Any]]:
    layers: List[Dict[str, Any]] = []
    for name, module in model.named_modules():
        if isinstance(module, (nn.Linear, nn.LayerNorm)):
            params = int(sum(p.numel() for p in module.parameters()))
            if isinstance(module, nn.Linear):
                shape_desc = f"{module.in_features} -> {module.out_features}"
                layer_type = "Linear"
            else:
                shape_desc = f"{tuple(module.normalized_shape)}"
                layer_type = "LayerNorm"
            layers.append({
                "layer": name or module.__class__.__name__,
                "layer_type": layer_type,
                "shape": shape_desc,
                "params": params,
            })
    return layers[:8]


def _prepare_tabular_features(
    df: pd.DataFrame,
    target_col: Optional[str],
) -> Tuple[np.ndarray, Optional[np.ndarray], List[str], Optional[LabelEncoder], Dict[str, Any]]:
    """
    Prepares reproducible tabular features + raw input schema metadata so live
    What-If neural predictions apply the exact same encoding and medians.
    """
    data = df.copy()
    if len(data) > 4000:
        idx = np.linspace(0, len(data) - 1, 4000, dtype=int)
        data = data.iloc[idx].reset_index(drop=True)

    if target_col and target_col in data.columns:
        y_raw = data[target_col]
        X_df = data.drop(columns=[target_col])
    else:
        y_raw = None
        X_df = data

    parts: List[pd.DataFrame] = []
    schema: List[Dict[str, Any]] = []
    encoding_spec: List[Dict[str, Any]] = []

    for col in X_df.columns:
        s = X_df[col]
        if pd.api.types.is_numeric_dtype(s):
            s_num = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan)
            valid = s_num.dropna()
            med = float(valid.median()) if not valid.empty else 0.0
            vmin = float(valid.min()) if not valid.empty else 0.0
            vmax = float(valid.max()) if not valid.empty else 1.0
            parts.append(s_num.fillna(med).to_frame(name=col))
            encoding_spec.append({"col": col, "kind": "numeric", "median": med, "out_cols": [col]})
            schema.append({
                "name": col,
                "dtype": "numeric",
                "default_value": round(med, 4),
                "min_val": round(vmin, 4),
                "max_val": round(vmax, 4),
            })
        elif s.nunique(dropna=True) <= 20:
            s_cat = s.fillna("Missing").astype(str)
            categories = sorted(s_cat.unique().tolist())
            drop_first = len(categories) > 1
            dummies = pd.get_dummies(s_cat, prefix=col, drop_first=drop_first, dtype=float)
            if not dummies.empty:
                kept_cats = categories[1:] if drop_first else categories
                out_cols = [f"{col}_{c}" for c in kept_cats]
                dummies.columns = out_cols
                parts.append(dummies)
                mode_val = str(s_cat.mode().iloc[0]) if not s_cat.mode().empty else categories[0]
                encoding_spec.append({
                    "col": col,
                    "kind": "categorical",
                    "categories": categories,
                    "kept_cats": kept_cats,
                    "mode": mode_val,
                    "out_cols": out_cols,
                })
                schema.append({
                    "name": col,
                    "dtype": "categorical",
                    "default_value": mode_val,
                    "options": categories[:12],
                })

    if parts:
        X_processed = pd.concat(parts, axis=1)
    else:
        X_processed = pd.DataFrame({"feat_1": np.arange(len(data), dtype=float), "feat_2": np.ones(len(data), dtype=float)})
        encoding_spec = [
            {"col": "feat_1", "kind": "numeric", "median": float(len(data) / 2.0), "out_cols": ["feat_1"]},
            {"col": "feat_2", "kind": "numeric", "median": 1.0, "out_cols": ["feat_2"]},
        ]
        schema = [
            {"name": "feat_1", "dtype": "numeric", "default_value": 1.0, "min_val": 0.0, "max_val": float(max(1, len(data)))},
            {"name": "feat_2", "dtype": "numeric", "default_value": 1.0, "min_val": 0.0, "max_val": 2.0},
        ]

    feature_names = list(X_processed.columns)
    X_vals = np.nan_to_num(X_processed.fillna(0.0).values.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)

    y_vals = None
    label_enc = None
    if y_raw is not None:
        if pd.api.types.is_numeric_dtype(y_raw):
            y_clean = pd.to_numeric(y_raw, errors="coerce").replace([np.inf, -np.inf], np.nan)
            med_y = float(y_clean.median()) if y_clean.notna().any() else 0.0
            y_vals = y_clean.fillna(med_y).values.astype(np.float32)
        else:
            label_enc = LabelEncoder()
            y_vals = label_enc.fit_transform(y_raw.fillna("Missing").astype(str)).astype(np.int64)

    default_sample = {item["name"]: item["default_value"] for item in schema[:8]}
    prep_meta = {
        "schema": schema[:8],
        "encoding_spec": encoding_spec,
        "feature_names": feature_names,
        "default_sample": default_sample,
        "raw_df": data,
    }
    return X_vals, y_vals, feature_names, label_enc, prep_meta


def _encode_single_sample(features: Dict[str, Any], artifacts: Dict[str, Any]) -> np.ndarray:
    """Encodes a user-submitted dictionary of raw feature values into scaled model input."""
    encoding_spec = artifacts["encoding_spec"]
    vec: List[float] = []
    for spec in encoding_spec:
        col = spec["col"]
        if spec["kind"] == "numeric":
            raw_v = features.get(col, spec["median"])
            try:
                val = float(raw_v)
                if not np.isfinite(val):
                    val = float(spec["median"])
            except Exception:
                val = float(spec["median"])
            vec.append(val)
        else:
            raw_cat = str(features.get(col, spec["mode"]))
            for cat in spec["kept_cats"]:
                vec.append(1.0 if raw_cat == cat else 0.0)
    arr = np.array([vec], dtype=np.float32)
    arr_scaled = np.nan_to_num(artifacts["x_scaler"].transform(arr), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return arr_scaled


def _train_supervised_pytorch_model(
    model: nn.Module,
    X_train_t: torch.Tensor,
    y_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    y_val_t: torch.Tensor,
    problem_type: str,
    epochs: int,
    learning_rate: float,
    y_mean: float = 0.0,
    y_std: float = 1.0,
    unique_classes: Optional[np.ndarray] = None,
    y_val_np: Optional[np.ndarray] = None,
) -> Tuple[List[float], List[float], List[float], Dict[str, float], str, float, float]:
    """Trains a PyTorch supervised tabular model (MLP or ResNet) and records epoch curves."""
    t0 = time.time()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion: nn.Module = nn.CrossEntropyLoss() if problem_type == "Classification" else nn.MSELoss()

    n_train = X_train_t.shape[0]
    batch_size = min(256, max(16, n_train))
    train_losses: List[float] = []
    val_losses: List[float] = []
    val_scores: List[float] = []

    for _ in range(epochs):
        model.train()
        if n_train > batch_size:
            perm = torch.randperm(n_train)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                xb = X_train_t[idx]
                yb = y_train_t[idx]
                optimizer.zero_grad()
                out = model(xb)
                if problem_type == "Regression":
                    out = out.squeeze(-1)
                loss = criterion(out, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1
            tr_loss = epoch_loss / max(1, batches)
        else:
            optimizer.zero_grad()
            out = model(X_train_t)
            if problem_type == "Regression":
                out = out.squeeze(-1)
            loss = criterion(out, y_train_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_loss = float(loss.item())

        scheduler.step()
        train_losses.append(round(tr_loss, 4))

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            if problem_type == "Regression":
                val_out_s = val_out.squeeze(-1)
                v_loss = float(criterion(val_out_s, y_val_t).item())
                preds_orig = val_out_s.cpu().numpy() * y_std + y_mean
                y_true_orig = y_val_np if y_val_np is not None else (y_val_t.cpu().numpy() * y_std + y_mean)
                score = float(r2_score(y_true_orig, preds_orig)) if len(y_true_orig) >= 2 else 0.0
                score = max(-1.0, min(1.0, score))
            else:
                v_loss = float(criterion(val_out, y_val_t).item())
                preds_cls = torch.argmax(val_out, dim=1).cpu().numpy()
                y_true_cls = y_val_t.cpu().numpy()
                score = float(f1_score(y_true_cls, preds_cls, average="weighted", zero_division=0))
        val_losses.append(round(v_loss, 4))
        val_scores.append(round(score, 4))

    duration_ms = round((time.time() - t0) * 1000.0, 1)

    model.eval()
    with torch.no_grad():
        final_out = model(X_val_t)
        if problem_type == "Classification":
            probs_t = torch.softmax(final_out, dim=1).cpu().numpy()
            preds_cls = np.argmax(probs_t, axis=1)
            y_true_cls = y_val_t.cpu().numpy()
            acc = float(accuracy_score(y_true_cls, preds_cls))
            f1 = float(f1_score(y_true_cls, preds_cls, average="weighted", zero_division=0))
            auc_val = 0.5
            try:
                uniq = np.unique(y_true_cls)
                if len(uniq) == 2 and probs_t.shape[1] >= 2:
                    auc_val = float(roc_auc_score(y_true_cls, probs_t[:, 1]))
                elif len(uniq) > 2 and unique_classes is not None and probs_t.shape[1] == len(unique_classes):
                    auc_val = float(roc_auc_score(y_true_cls, probs_t, labels=unique_classes, multi_class="ovr"))
            except Exception:
                pass
            primary_name = "F1 Score"
            primary_val = round(f1, 4)
            metrics = {
                "F1 Score": round(f1, 4),
                "Accuracy": round(acc, 4),
                "ROC AUC": round(auc_val, 4),
                "Val Loss": val_losses[-1] if val_losses else 0.0,
            }
        else:
            preds_orig = final_out.squeeze(-1).cpu().numpy() * y_std + y_mean
            y_true_orig = y_val_np if y_val_np is not None else (y_val_t.cpu().numpy() * y_std + y_mean)
            r2 = max(-1.0, float(r2_score(y_true_orig, preds_orig))) if len(y_true_orig) >= 2 else 0.0
            mae = float(mean_absolute_error(y_true_orig, preds_orig))
            rmse = float(np.sqrt(mean_squared_error(y_true_orig, preds_orig)))
            primary_name = "R2 Score"
            primary_val = round(r2, 4)
            metrics = {
                "R2 Score": round(r2, 4),
                "RMSE": round(rmse, 4),
                "MAE": round(mae, 4),
                "Val Loss": val_losses[-1] if val_losses else 0.0,
            }

    return train_losses, val_losses, val_scores, metrics, primary_name, primary_val, duration_ms


def _compute_input_gradient_attributions(
    model: nn.Module,
    X_eval_t: torch.Tensor,
    problem_type: str,
) -> np.ndarray:
    """Computes normalized |Input * Gradient| feature sensitivity via PyTorch autograd."""
    model.eval()
    x_in = X_eval_t.detach().clone().requires_grad_(True)
    with torch.enable_grad():
        out = model(x_in)
        if problem_type == "Classification":
            top_idx = out.argmax(dim=1, keepdim=True)
            target_scalar = out.gather(1, top_idx).sum()
        else:
            target_scalar = out.squeeze(-1).sum()
        model.zero_grad()
        target_scalar.backward()
        grads = x_in.grad.detach() if x_in.grad is not None else torch.zeros_like(x_in)

    saliency = (x_in.detach() * grads).abs().mean(dim=0).cpu().numpy().astype(float)
    total = float(saliency.sum())
    if total > 1e-8:
        saliency = saliency / total
    else:
        saliency = np.ones_like(saliency) / max(1, len(saliency))
    return saliency


def _train_autoencoder(
    ae_model: TabularAutoencoder,
    X_train_t: torch.Tensor,
    X_val_t: torch.Tensor,
    X_all_t: torch.Tensor,
    feature_names: List[str],
    raw_df: pd.DataFrame,
    epochs: int,
    learning_rate: float,
) -> Tuple[List[float], List[float], Dict[str, Any], np.ndarray, float, float]:
    """Trains TabularAutoencoder and extracts reconstruction MSE anomaly insights."""
    t0 = time.time()
    optimizer = torch.optim.AdamW(ae_model.parameters(), lr=learning_rate, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.MSELoss()

    n_train = X_train_t.shape[0]
    batch_size = min(256, max(16, n_train))
    train_losses: List[float] = []
    val_losses: List[float] = []

    for _ in range(epochs):
        ae_model.train()
        if n_train > batch_size:
            perm = torch.randperm(n_train)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n_train, batch_size):
                xb = X_train_t[perm[start : start + batch_size]]
                optimizer.zero_grad()
                recon, _ = ae_model(xb)
                loss = criterion(recon, xb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(ae_model.parameters(), 2.0)
                optimizer.step()
                epoch_loss += float(loss.item())
                batches += 1
            tr_loss = epoch_loss / max(1, batches)
        else:
            optimizer.zero_grad()
            recon, _ = ae_model(X_train_t)
            loss = criterion(recon, X_train_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ae_model.parameters(), 2.0)
            optimizer.step()
            tr_loss = float(loss.item())
        scheduler.step()
        train_losses.append(round(tr_loss, 4))

        ae_model.eval()
        with torch.no_grad():
            v_recon, _ = ae_model(X_val_t)
            v_loss = float(criterion(v_recon, X_val_t).item())
        val_losses.append(round(v_loss, 4))

    duration_ms = round((time.time() - t0) * 1000.0, 1)

    ae_model.eval()
    with torch.no_grad():
        all_recon, _ = ae_model(X_all_t)
        sq_err = ((X_all_t - all_recon) ** 2).cpu().numpy()
        row_mse = sq_err.mean(axis=1)

    threshold = float(np.percentile(row_mse, 95))
    if threshold <= 1e-8:
        threshold = float(row_mse.mean() + 2.0 * row_mse.std() + 1e-6)

    anomaly_mask = row_mse > threshold
    if not anomaly_mask.any() and len(row_mse) >= 5 and row_mse.max() > row_mse.min() + 1e-7:
        anomaly_mask[int(np.argmax(row_mse))] = True

    flagged_count = int(anomaly_mask.sum())
    total_eval = int(len(row_mse))
    anomaly_rate_pct = round(flagged_count / max(1, total_eval) * 100.0, 1)
    mean_normal_mse = float(row_mse[~anomaly_mask].mean()) if (~anomaly_mask).any() else float(row_mse.mean())
    mean_anomaly_mse = float(row_mse[anomaly_mask].mean()) if anomaly_mask.any() else float(row_mse.max())

    # Explained reconstruction R^2 across standardized features
    total_var = float(np.var(X_all_t.cpu().numpy())) + 1e-8
    recon_r2 = max(0.0, min(0.999, 1.0 - float(row_mse.mean()) / total_var))

    # Sorted reconstruction error curve (up to 40 quantiles)
    sorted_errs = np.sort(row_mse)
    sample_idx = np.linspace(0, len(sorted_errs) - 1, min(40, len(sorted_errs)), dtype=int)
    error_curve = [
        {
            "rank_pct": round(float(pos / max(1, len(sorted_errs) - 1) * 100.0), 1),
            "recon_error": round(float(sorted_errs[pos]), 4),
            "threshold": round(threshold, 4),
            "is_anomaly": bool(sorted_errs[pos] > threshold),
        }
        for pos in sample_idx
    ]

    # Per-feature reconstruction error breakdown
    normal_feat_mse = sq_err[~anomaly_mask].mean(axis=0) if (~anomaly_mask).any() else sq_err.mean(axis=0)
    anom_feat_mse = sq_err[anomaly_mask].mean(axis=0) if anomaly_mask.any() else sq_err.max(axis=0)
    feat_errors = sorted(
        [
            {
                "feature": feature_names[i],
                "normal_mse": round(float(normal_feat_mse[i]), 4),
                "anomaly_mse": round(float(anom_feat_mse[i]), 4),
            }
            for i in range(len(feature_names))
        ],
        key=lambda x: x["anomaly_mse"],
        reverse=True,
    )

    # Top anomalous records (with raw row snapshot so UI can inspect or test in What-If predictor)
    top_indices = np.argsort(row_mse)[::-1][:6]
    err_std = float(row_mse.std()) + 1e-6
    err_mean = float(row_mse.mean())
    raw_cols = list(raw_df.columns)[:6]
    top_anomalies: List[Dict[str, Any]] = []
    for ridx in top_indices:
        ridx_int = int(ridx)
        driver_idx = int(np.argmax(sq_err[ridx_int]))
        row_obj = raw_df.iloc[ridx_int] if ridx_int < len(raw_df) else None
        raw_values = (
            {str(c): clean_val(row_obj[c]) if isinstance(row_obj[c], (int, float, np.number)) else str(row_obj[c]) for c in raw_cols}
            if row_obj is not None
            else {}
        )
        top_anomalies.append({
            "row_index": ridx_int + 1,
            "recon_error": round(float(row_mse[ridx_int]), 4),
            "z_score": round(float((row_mse[ridx_int] - err_mean) / err_std), 2),
            "severity_ratio": round(float(row_mse[ridx_int] / max(1e-6, threshold)), 2),
            "is_anomaly": bool(anomaly_mask[ridx_int]),
            "top_driver_feature": feature_names[driver_idx] if driver_idx < len(feature_names) else "feature_1",
            "raw_values": raw_values,
        })

    anomaly_payload = {
        "threshold": round(threshold, 4),
        "flagged_count": flagged_count,
        "total_evaluated": total_eval,
        "anomaly_rate_pct": anomaly_rate_pct,
        "mean_normal_mse": round(mean_normal_mse, 4),
        "mean_anomaly_mse": round(mean_anomaly_mse, 4),
        "recon_r2": round(recon_r2, 4),
        "latent_dim": ae_model.latent_dim,
        "error_curve": error_curve,
        "feature_reconstruction_errors": feat_errors[:8],
        "top_anomalies": top_anomalies,
    }
    return train_losses, val_losses, anomaly_payload, normal_feat_mse, round(recon_r2, 4), duration_ms


def _config_cache_key(
    dataset_id: str,
    target_col: Optional[str],
    epochs: int,
    hidden_dim: int,
    learning_rate: float,
    dropout: float,
) -> str:
    raw = f"{dataset_id}|{target_col or ''}|{epochs}|{hidden_dim}|{learning_rate:.5f}|{dropout:.3f}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def run_tabular_deep_learning(
    df: pd.DataFrame,
    dataset_id: Optional[str] = None,
    target_col: Optional[str] = None,
    epochs: int = 20,
    hidden_dim: int = 64,
    learning_rate: float = 0.005,
    dropout: float = 0.15,
    force_retrain: bool = False,
) -> Dict[str, Any]:
    """
    Trains three genuine PyTorch Tabular Deep Learning models on the active dataset:
      1. TabularMLP (Multi-Layer Perceptron with LayerNorm + GELU)
      2. TabularResNet (Residual Tabular Network with skip blocks)
      3. TabularAutoencoder (Unsupervised reconstruction & anomaly detector)
    """
    if df is None or df.empty or len(df) < 2:
        raise ValueError("Dataset requires at least 2 rows for PyTorch tabular deep learning.")

    ds_id = str(dataset_id or df.attrs.get("id", "active-dataset"))
    ds_name = str(df.attrs.get("name", "Active Dataset"))

    safe_epochs = int(np.clip(epochs, 10, 120))
    safe_hidden = int(np.clip(hidden_dim, 16, 256))
    safe_lr = float(np.clip(learning_rate, 0.0005, 0.05))
    safe_dropout = float(np.clip(dropout, 0.0, 0.5))

    detected_prob, auto_target, _ = detect_problem_type(df)
    effective_prob, ml_target = _resolve_ml_task(df, detected_prob, target_col or auto_target)

    cfg_key = _config_cache_key(ds_id, ml_target, safe_epochs, safe_hidden, safe_lr, safe_dropout)
    with _DL_LOCK:
        if not force_retrain and ds_id in _DEEP_LEARNING_CACHE and _DEEP_LEARNING_CACHE[ds_id].get("_cfg_key") == cfg_key:
            cached = dict(_DEEP_LEARNING_CACHE[ds_id])
            cached.pop("_cfg_key", None)
            return cached

    _set_deterministic_seed(42)
    df_dl = df.sample(n=1000, random_state=42).reset_index(drop=True) if len(df) > 1000 else df
    X_raw, y_raw, feature_names, label_enc, prep_meta = _prepare_tabular_features(df_dl, ml_target)

    # Handle unsupervised / single-column datasets cleanly by projecting self-supervised target
    if effective_prob == "Clustering" or y_raw is None:
        problem_type = "Regression"
        target_name = ml_target or f"{feature_names[0]} (Self-Supervised)"
        y_sup = X_raw[:, 0].astype(np.float32)
    elif effective_prob == "Classification":
        problem_type = "Classification"
        target_name = ml_target or "target"
        if label_enc is None:
            label_enc = LabelEncoder()
            y_sup = label_enc.fit_transform(y_raw.astype(str)).astype(np.int64)
        else:
            y_sup = np.asarray(y_raw, dtype=np.int64)
    else:
        problem_type = "Regression"
        target_name = ml_target or "target"
        y_sup = np.asarray(y_raw, dtype=np.float32)

    n_samples, in_dim = X_raw.shape

    if n_samples < 4:
        X_train_raw, X_val_raw = X_raw, X_raw
        y_train_raw, y_val_raw = y_sup, y_sup
    else:
        test_sz: Any = 1 if n_samples < 6 else 0.22
        if problem_type == "Classification":
            uniq, counts = np.unique(y_sup, return_counts=True)
            n_test = test_sz if isinstance(test_sz, int) else int(round(n_samples * test_sz))
            stratify = y_sup if (len(uniq) >= 2 and min(counts) >= 2 and n_test >= len(uniq) and (n_samples - n_test) >= len(uniq)) else None
        else:
            stratify = None
        X_train_raw, X_val_raw, y_train_raw, y_val_raw = train_test_split(
            X_raw, y_sup, test_size=test_sz, random_state=42, stratify=stratify
        )

    # Fit feature scaler strictly on train split (zero data leakage)
    x_scaler = StandardScaler()
    X_train_s = np.nan_to_num(x_scaler.fit_transform(X_train_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_val_s = np.nan_to_num(x_scaler.transform(X_val_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    X_all_s = np.nan_to_num(x_scaler.transform(X_raw), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    X_train_t = torch.from_numpy(X_train_s)
    X_val_t = torch.from_numpy(X_val_s)
    X_all_t = torch.from_numpy(X_all_s)

    if problem_type == "Classification":
        unique_classes = np.unique(y_sup)
        out_dim = max(2, int(len(unique_classes)))
        y_train_t = torch.from_numpy(y_train_raw.astype(np.int64))
        y_val_t = torch.from_numpy(y_val_raw.astype(np.int64))
        y_mean, y_std = 0.0, 1.0
        y_val_orig = None
        class_labels = [str(c) for c in (label_enc.classes_ if label_enc is not None else unique_classes)]
    else:
        unique_classes = None
        out_dim = 1
        y_mean = float(np.mean(y_train_raw))
        y_std = float(np.std(y_train_raw))
        if y_std < 1e-6:
            y_std = 1.0
        y_train_z = ((y_train_raw - y_mean) / y_std).astype(np.float32)
        y_val_z = ((y_val_raw - y_mean) / y_std).astype(np.float32)
        y_train_t = torch.from_numpy(y_train_z)
        y_val_t = torch.from_numpy(y_val_z)
        y_val_orig = y_val_raw.astype(np.float32)
        class_labels = []

    # 1. Train TabularMLP
    mlp_model = TabularMLP(in_dim=in_dim, hidden_dim=safe_hidden, out_dim=out_dim, dropout=safe_dropout)
    mlp_tr, mlp_val, mlp_scores, mlp_metrics, mlp_pname, mlp_pval, mlp_ms = _train_supervised_pytorch_model(
        mlp_model, X_train_t, y_train_t, X_val_t, y_val_t,
        problem_type, safe_epochs, safe_lr, y_mean, y_std, unique_classes, y_val_orig
    )

    # 2. Train TabularResNet
    resnet_model = TabularResNet(in_dim=in_dim, hidden_dim=safe_hidden, out_dim=out_dim, dropout=safe_dropout)
    res_tr, res_val, res_scores, res_metrics, res_pname, res_pval, res_ms = _train_supervised_pytorch_model(
        resnet_model, X_train_t, y_train_t, X_val_t, y_val_t,
        problem_type, safe_epochs, safe_lr, y_mean, y_std, unique_classes, y_val_orig
    )

    # 3. Train TabularAutoencoder
    ae_model = TabularAutoencoder(in_dim=in_dim, hidden_dim=safe_hidden)
    ae_tr, ae_val, anomaly_payload, ae_feat_mse, ae_r2, ae_ms = _train_autoencoder(
        ae_model, X_train_t, X_val_t, X_all_t, feature_names, prep_meta["raw_df"], safe_epochs, safe_lr
    )

    # 4. Input-Gradient feature attributions across both supervised neural models
    mlp_attr = _compute_input_gradient_attributions(mlp_model, X_val_t, problem_type)
    res_attr = _compute_input_gradient_attributions(resnet_model, X_val_t, problem_type)
    ae_norm = ae_feat_mse / max(1e-8, float(ae_feat_mse.sum()))

    attr_order = np.argsort(0.55 * res_attr + 0.45 * mlp_attr)[::-1][:10]
    feature_attributions = [
        {
            "feature": feature_names[idx],
            "resnet_importance": round(float(res_attr[idx] * 100.0), 2),
            "mlp_importance": round(float(mlp_attr[idx] * 100.0), 2),
            "autoencoder_recon_share": round(float(ae_norm[idx] * 100.0), 2),
        }
        for idx in attr_order
    ]

    # 5. Epoch Loss & Score Curves
    loss_curves = [
        {
            "epoch": ep + 1,
            "mlp_train_loss": mlp_tr[ep],
            "mlp_val_loss": mlp_val[ep],
            "resnet_train_loss": res_tr[ep],
            "resnet_val_loss": res_val[ep],
            "ae_train_loss": ae_tr[ep],
            "ae_val_loss": ae_val[ep],
            "mlp_val_score": mlp_scores[ep],
            "resnet_val_score": res_scores[ep],
        }
        for ep in range(safe_epochs)
    ]

    # 6. Build Architecture Comparison Summary
    best_sup = "TabularResNet" if res_pval >= mlp_pval else "TabularMLP"
    architecture_comparison = [
        {
            "architecture": "TabularResNet",
            "display_name": "TabularResNet (Residual Skip Blocks)",
            "paradigm": f"Supervised Deep Learning ({problem_type})",
            "parameters": _count_parameters(resnet_model),
            "training_time_ms": res_ms,
            "primary_metric_name": res_pname,
            "primary_metric_value": res_pval,
            "final_train_loss": res_tr[-1],
            "final_val_loss": res_val[-1],
            "metrics": res_metrics,
            "is_best_supervised": best_sup == "TabularResNet",
            "layers": _describe_model_layers(resnet_model),
        },
        {
            "architecture": "TabularMLP",
            "display_name": "TabularMLP (LayerNorm + GELU)",
            "paradigm": f"Supervised Deep Learning ({problem_type})",
            "parameters": _count_parameters(mlp_model),
            "training_time_ms": mlp_ms,
            "primary_metric_name": mlp_pname,
            "primary_metric_value": mlp_pval,
            "final_train_loss": mlp_tr[-1],
            "final_val_loss": mlp_val[-1],
            "metrics": mlp_metrics,
            "is_best_supervised": best_sup == "TabularMLP",
            "layers": _describe_model_layers(mlp_model),
        },
        {
            "architecture": "TabularAutoencoder",
            "display_name": "TabularAutoencoder (Anomaly Detector)",
            "paradigm": "Unsupervised Reconstruction",
            "parameters": _count_parameters(ae_model),
            "training_time_ms": ae_ms,
            "primary_metric_name": "Recon R2",
            "primary_metric_value": ae_r2,
            "final_train_loss": ae_tr[-1],
            "final_val_loss": ae_val[-1],
            "metrics": {
                "Recon R2": ae_r2,
                "Anomaly Threshold": anomaly_payload["threshold"],
                "Flagged Anomalies": float(anomaly_payload["flagged_count"]),
                "Val MSE Loss": ae_val[-1],
            },
            "is_best_supervised": False,
            "layers": _describe_model_layers(ae_model),
        },
    ]

    payload: Dict[str, Any] = {
        "dataset_id": ds_id,
        "dataset_name": ds_name,
        "framework": f"PyTorch {torch.__version__}",
        "device": "cpu",
        "problem_type": problem_type,
        "target_column": target_name,
        "best_architecture": best_sup,
        "num_features": int(in_dim),
        "sample_count": int(n_samples),
        "train_samples": int(X_train_t.shape[0]),
        "val_samples": int(X_val_t.shape[0]),
        "hyperparameters": {
            "epochs": safe_epochs,
            "hidden_dim": safe_hidden,
            "learning_rate": safe_lr,
            "dropout": safe_dropout,
            "optimizer": "AdamW",
            "scheduler": "CosineAnnealingLR",
        },
        "architecture_comparison": architecture_comparison,
        "loss_curves": loss_curves,
        "feature_attributions": feature_attributions,
        "anomaly_detection": anomaly_payload,
        "input_schema": prep_meta["schema"],
        "default_sample": prep_meta["default_sample"],
        "created_at": pd.Timestamp.now().isoformat(),
    }

    with _DL_LOCK:
        _DEEP_LEARNING_CACHE[ds_id] = {**payload, "_cfg_key": cfg_key}
        _TRAINED_ARTIFACTS_CACHE[ds_id] = {
            "mlp_model": mlp_model,
            "resnet_model": resnet_model,
            "ae_model": ae_model,
            "x_scaler": x_scaler,
            "encoding_spec": prep_meta["encoding_spec"],
            "feature_names": feature_names,
            "problem_type": problem_type,
            "target_column": target_name,
            "y_mean": y_mean,
            "y_std": y_std,
            "class_labels": class_labels,
            "ae_threshold": anomaly_payload["threshold"],
        }
    return payload


def get_cached_tabular_dl(dataset_id: Optional[str]) -> Optional[Dict[str, Any]]:
    if dataset_id and dataset_id in _DEEP_LEARNING_CACHE:
        res = dict(_DEEP_LEARNING_CACHE[dataset_id])
        res.pop("_cfg_key", None)
        return res
    return None


def predict_tabular_deep_learning(
    df: pd.DataFrame,
    dataset_id: str,
    features: Dict[str, Any],
) -> Dict[str, Any]:
    """Runs live neural inference across TabularResNet, TabularMLP, and TabularAutoencoder."""
    if dataset_id not in _TRAINED_ARTIFACTS_CACHE:
        run_tabular_deep_learning(df, dataset_id=dataset_id)

    artifacts = _TRAINED_ARTIFACTS_CACHE[dataset_id]
    x_t = torch.from_numpy(_encode_single_sample(features, artifacts))

    mlp_model: nn.Module = artifacts["mlp_model"]
    resnet_model: nn.Module = artifacts["resnet_model"]
    ae_model: TabularAutoencoder = artifacts["ae_model"]
    problem_type: str = artifacts["problem_type"]
    ae_threshold: float = float(artifacts["ae_threshold"])

    mlp_model.eval()
    resnet_model.eval()
    ae_model.eval()

    with torch.no_grad():
        mlp_out = mlp_model(x_t)
        res_out = resnet_model(x_t)
        ae_recon, _ = ae_model(x_t)
        sq_err = ((x_t - ae_recon) ** 2).squeeze(0).cpu().numpy()
        recon_mse = float(sq_err.mean())
        driver_idx = int(np.argmax(sq_err))
        driver_feature = artifacts["feature_names"][driver_idx] if driver_idx < len(artifacts["feature_names"]) else "feature_1"

        if problem_type == "Classification":
            mlp_probs = torch.softmax(mlp_out, dim=1).squeeze(0).cpu().numpy()
            res_probs = torch.softmax(res_out, dim=1).squeeze(0).cpu().numpy()
            labels: List[str] = artifacts["class_labels"]

            mlp_idx = int(np.argmax(mlp_probs))
            res_idx = int(np.argmax(res_probs))
            mlp_pred = labels[mlp_idx] if mlp_idx < len(labels) else str(mlp_idx)
            res_pred = labels[res_idx] if res_idx < len(labels) else str(res_idx)
            mlp_conf = round(float(mlp_probs[mlp_idx] * 100.0), 1)
            res_conf = round(float(res_probs[res_idx] * 100.0), 1)
        else:
            y_mean = float(artifacts["y_mean"])
            y_std = float(artifacts["y_std"])
            mlp_pred = round(float(mlp_out.squeeze().item() * y_std + y_mean), 4)
            res_pred = round(float(res_out.squeeze().item() * y_std + y_mean), 4)
            mlp_conf = None
            res_conf = None

    return {
        "dataset_id": dataset_id,
        "problem_type": problem_type,
        "target_column": artifacts["target_column"],
        "resnet_prediction": res_pred,
        "resnet_confidence_pct": res_conf,
        "mlp_prediction": mlp_pred,
        "mlp_confidence_pct": mlp_conf,
        "autoencoder_recon_error": round(recon_mse, 4),
        "anomaly_threshold": round(ae_threshold, 4),
        "is_anomaly": bool(recon_mse > ae_threshold),
        "top_reconstruction_driver": driver_feature,
    }
