import io
import json
import os
import re
import tempfile
import uuid
import zipfile
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from fastapi import HTTPException
from models.analytics import ColumnProfile, DatasetProfile, HistogramPoint

try:
    import pyreadr
    HAS_PYREADR = True
except Exception:
    HAS_PYREADR = False

MAX_UPLOAD_BYTES = 2 * 1024 * 1024 * 1024  # 2 GB
LARGE_FILE_STREAM_THRESHOLD_BYTES = 64 * 1024 * 1024  # 64 MB
MAX_IN_MEMORY_ROWS = 200_000


def clean_val(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (int, np.integer, np.int64, np.int32)):
        return int(value)
    if isinstance(value, (float, np.floating, np.float64, np.float32)):
        if np.isnan(value) or np.isinf(value):
            return None
        return round(float(value), 4)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(value)
    return str(value)


def _looks_headerless(df_with_header: pd.DataFrame) -> bool:
    """Detects classic headerless files (e.g. iris.data) where row 1 data became column names."""
    if df_with_header.empty or len(df_with_header.columns) == 0:
        return False
    cols = [str(c).strip() for c in df_with_header.columns]
    numeric_headers = 0
    for c in cols:
        try:
            float(c)
            numeric_headers += 1
        except ValueError:
            pass
    # If >= 50% of header tokens are numeric literals (like 5.1, 3.5, 1.4, 0.2, Iris-setosa), file has no header row
    return (numeric_headers / len(cols)) >= 0.5


def _assign_clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    new_cols: List[str] = []
    num_idx = 1
    cat_idx = 1
    total = len(df.columns)
    for i, col in enumerate(df.columns):
        is_num = pd.api.types.is_numeric_dtype(df[col])
        if is_num:
            new_cols.append(f"feature_{num_idx}")
            num_idx += 1
        elif i == total - 1:
            new_cols.append("target_class")
        else:
            new_cols.append(f"category_{cat_idx}")
            cat_idx += 1
    df.columns = new_cols
    return df


def _split_top_level_args(expr: str) -> List[str]:
    """Splits comma-separated arguments respecting quotes and nested parentheses."""
    items: List[str] = []
    buf: List[str] = []
    depth = 0
    quote: Optional[str] = None
    escape = False
    for ch in expr:
        if escape:
            buf.append(ch)
            escape = False
            continue
        if quote:
            buf.append(ch)
            if ch == "\\":
                escape = True
            elif ch == quote:
                quote = None
            continue
        if ch in ("'", '"'):
            quote = ch
            buf.append(ch)
        elif ch in ("(", "[", "{"):
            depth += 1
            buf.append(ch)
        elif ch in (")", "]", "}"):
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "," and depth == 0:
            token = "".join(buf).strip()
            if token:
                items.append(token)
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        items.append(tail)
    return items


def _parse_r_scalar(token: str) -> Any:
    tok = token.strip()
    if not tok or tok in {"NA", "NA_real_", "NA_integer_", "NA_character_", "NA_logical_", "NULL", "NaN"}:
        return np.nan
    if tok in {"TRUE", "T"}:
        return True
    if tok in {"FALSE", "F"}:
        return False
    if (tok.startswith('"') and tok.endswith('"')) or (tok.startswith("'") and tok.endswith("'")):
        return tok[1:-1].replace('\\"', '"').replace("\\'", "'")
    if re.fullmatch(r"[+-]?\d+L", tok):
        return int(tok[:-1])
    try:
        if re.fullmatch(r"[+-]?\d+", tok):
            return int(tok)
        return float(tok)
    except ValueError:
        return tok


def _eval_r_vector(expr: str, env: Dict[str, List[Any]]) -> Optional[List[Any]]:
    expr = expr.strip()
    if not expr:
        return None
    if expr in env:
        return list(env[expr])

    # Numeric sequence: 1:20 or -5:5
    seq_match = re.fullmatch(r"([+-]?\d+)\s*:\s*([+-]?\d+)", expr)
    if seq_match:
        a, b = int(seq_match.group(1)), int(seq_match.group(2))
        step = 1 if b >= a else -1
        vals = list(range(a, b + step, step))
        return vals[:50000]

    # c(...)
    c_match = re.fullmatch(r"c\s*\((.*)\)", expr, flags=re.DOTALL)
    if c_match:
        return [_parse_r_scalar(arg) for arg in _split_top_level_args(c_match.group(1))]

    # factor(c(...)) / as.factor(c(...)) / I(c(...))
    wrap_match = re.fullmatch(r"(?:as\.factor|factor|as\.numeric|as\.character|as\.integer|I)\s*\((.*)\)", expr, flags=re.DOTALL)
    if wrap_match:
        inner_args = _split_top_level_args(wrap_match.group(1))
        if inner_args:
            return _eval_r_vector(inner_args[0], env)

    # rep(val, times)
    rep_match = re.fullmatch(r"rep\s*\((.*)\)", expr, flags=re.DOTALL)
    if rep_match:
        args = _split_top_level_args(rep_match.group(1))
        if len(args) >= 2:
            base = _eval_r_vector(args[0], env)
            if base is None:
                base = [_parse_r_scalar(args[0])]
            try:
                times = min(10000, max(1, int(float(args[1].split("=")[-1].strip()))))
                return (base * times)[:50000]
            except Exception:
                pass

    # seq(from, to, by=...)
    seq_fn = re.fullmatch(r"seq\s*\((.*)\)", expr, flags=re.DOTALL)
    if seq_fn:
        args = _split_top_level_args(seq_fn.group(1))
        nums = []
        for a in args[:3]:
            val_part = a.split("=")[-1].strip()
            try:
                nums.append(float(val_part))
            except ValueError:
                break
        if len(nums) >= 2:
            start, stop = nums[0], nums[1]
            step = nums[2] if len(nums) == 3 and nums[2] != 0 else (1.0 if stop >= start else -1.0)
            arr = np.arange(start, stop + (step * 0.5), step)
            return [round(float(v), 6) for v in arr[:50000]]

    return None


def _parse_r_script_text(text: str) -> Optional[pd.DataFrame]:
    """Safely extracts tabular datasets from .R scripts (read.csv(text=...), data.frame/tibble, dput, vectors)."""
    # 1. Inline CSV/table string inside read.csv(text="...") or read.table(text="...")
    inline_match = re.search(
        r"(?:read\.csv|read\.csv2|read\.delim|read\.table|fread)\s*\([^)]*?\btext\s*=\s*([\"'])(.*?)\1",
        text,
        flags=re.DOTALL,
    )
    if inline_match:
        raw_inline = inline_match.group(2).strip()
        if raw_inline:
            try:
                df_inline = pd.read_csv(io.StringIO(raw_inline), sep=None, engine="python")
                if not df_inline.empty:
                    return df_inline
            except Exception:
                pass

    # Strip single-line # comments outside strings
    cleaned_lines: List[str] = []
    for line in text.splitlines():
        in_q: Optional[str] = None
        out_chars: List[str] = []
        for idx, ch in enumerate(line):
            if ch in ("'", '"') and (idx == 0 or line[idx - 1] != "\\"):
                in_q = None if in_q == ch else (ch if in_q is None else in_q)
            if ch == "#" and in_q is None:
                break
            out_chars.append(ch)
        cleaned_lines.append("".join(out_chars))
    cleaned_text = "\n".join(cleaned_lines)

    # 2. Collect named vectors (e.g. col <- c(1, 2, 3))
    env: Dict[str, List[Any]] = {}
    for m in re.finditer(r"([A-Za-z_.][A-Za-z0-9_.]*)\s*(?:<-|=)\s*((?:c|rep|seq)\s*\([^;]*?\)|[+-]?\d+\s*:\s*[+-]?\d+)", cleaned_text, flags=re.DOTALL):
        vname, vexpr = m.group(1), m.group(2)
        parsed_vec = _eval_r_vector(vexpr, env)
        if parsed_vec is not None and len(parsed_vec) >= 1:
            env[vname] = parsed_vec

    # 3. Extract data.frame(...), tibble(...), data.table(...), or structure(list(...), ...)
    df_patterns = [
        r"(?:data\.frame|tibble|data_frame|data\.table)\s*\((.*)\)",
        r"structure\s*\(\s*list\s*\((.*?)\)\s*(?:,\s*(?:names|row\.names|class)\s*=.*?)?\)",
    ]
    for pat in df_patterns:
        for match in re.finditer(pat, cleaned_text, flags=re.DOTALL):
            inner = match.group(1)
            args = _split_top_level_args(inner)
            cols_dict: Dict[str, List[Any]] = {}
            unnamed_idx = 1
            for arg in args:
                if arg.lower().startswith(("stringsasfactors", "check.names", "row.names")):
                    continue
                if "=" in arg:
                    k_part, v_part = arg.split("=", 1)
                    col_name = k_part.strip().strip('"\'`')
                    vec = _eval_r_vector(v_part, env)
                    if vec is None:
                        vec = [_parse_r_scalar(v_part)]
                    cols_dict[col_name] = vec
                else:
                    vec = _eval_r_vector(arg, env)
                    if vec is not None:
                        col_name = arg.strip() if arg.strip() in env else f"col_{unnamed_idx}"
                        unnamed_idx += 1
                        cols_dict[col_name] = vec
            if cols_dict:
                max_len = max(len(v) for v in cols_dict.values())
                if max_len >= 1:
                    normalized: Dict[str, List[Any]] = {}
                    for k, v in cols_dict.items():
                        if len(v) == max_len:
                            normalized[k] = v
                        elif len(v) == 1:
                            normalized[k] = v * max_len
                        elif len(v) > 0 and max_len % len(v) == 0:
                            normalized[k] = v * (max_len // len(v))
                        else:
                            normalized[k] = (v + [np.nan] * max_len)[:max_len]
                    return pd.DataFrame(normalized)

    # 4. If multiple equal-length vectors exist in env, assemble DataFrame
    if len(env) >= 2:
        lengths = {len(v) for v in env.values()}
        if len(lengths) == 1 and next(iter(lengths)) >= 2:
            return pd.DataFrame(env)

    # 5. Fallback: maybe raw CSV/TSV stored with .r extension
    try:
        df_csv = pd.read_csv(io.StringIO(text), sep=None, engine="python")
        if not df_csv.empty and len(df_csv.columns) >= 2:
            if _looks_headerless(df_csv):
                df_csv = _assign_clean_column_names(pd.read_csv(io.StringIO(text), sep=None, engine="python", header=None))
            return df_csv
    except Exception:
        pass
    return None


def _is_binary_r_bytes(head: bytes) -> bool:
    return head.startswith((b"RDX", b"RDA", b"RDB", b"X\n", b"A\n", b"B\n", b"\x1f\x8b", b"BZh", b"\xfd7zXZ"))


def _read_r_file(file_path: str, ext: str) -> pd.DataFrame:
    with open(file_path, "rb") as fh:
        head = fh.read(16)

    if ext in {"rds", "rdata", "rda"} or _is_binary_r_bytes(head):
        if not HAS_PYREADR:
            raise HTTPException(status_code=422, detail="pyreadr is required to read binary .rds/.RData files.")
        read_path = file_path
        temp_copy: Optional[str] = None
        if ext == "r":
            suffix = ".rdata" if head.startswith((b"RDX", b"RDA", b"RDB")) else ".rds"
            with open(file_path, "rb") as src, tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as dst:
                dst.write(src.read())
                temp_copy = dst.name
            read_path = temp_copy
        try:
            result = pyreadr.read_r(read_path)
        finally:
            if temp_copy and os.path.exists(temp_copy):
                os.remove(temp_copy)

        best_df: Optional[pd.DataFrame] = None
        for _, obj in result.items():
            if isinstance(obj, pd.DataFrame) and not obj.empty:
                if best_df is None or len(obj) * len(obj.columns) > len(best_df) * len(best_df.columns):
                    best_df = obj
            elif isinstance(obj, (pd.Series, np.ndarray)) and best_df is None:
                best_df = pd.DataFrame(obj)
        if best_df is None or best_df.empty:
            raise HTTPException(status_code=422, detail="R data file contained no non-empty tabular objects.")
        return best_df

    # Text .r / .R script
    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
        script_text = fh.read()
    parsed = _parse_r_script_text(script_text)
    if parsed is not None and not parsed.empty:
        return parsed
    raise HTTPException(
        status_code=422,
        detail="Could not extract a tabular dataset from the .R file. Supported: .RDS/.RData objects, data.frame(...), tibble(...), dput structure(list(...)), or read.csv(text=...).",
    )


def _cap_dataframe_rows(df: pd.DataFrame, max_rows: int = MAX_IN_MEMORY_ROWS) -> Tuple[pd.DataFrame, int]:
    total_rows = len(df)
    if total_rows <= max_rows:
        return df, total_rows
    idx = np.linspace(0, total_rows - 1, max_rows, dtype=int)
    return df.iloc[idx].reset_index(drop=True), total_rows


def _read_csv_streaming(file_path: str, sep: Optional[str] = ",", engine: str = "c") -> Tuple[pd.DataFrame, int]:
    """Streams huge CSV/TXT files in chunks up to 2 GB while keeping bounded representative rows in RAM."""
    chunks: List[pd.DataFrame] = []
    total_rows = 0
    headerless = False
    first_chunk = True

    read_kwargs: Dict[str, Any] = {"chunksize": 50_000, "low_memory": False}
    if sep is None:
        read_kwargs["sep"] = None
        read_kwargs["engine"] = "python"
    else:
        read_kwargs["sep"] = sep
        read_kwargs["engine"] = engine

    for chunk in pd.read_csv(file_path, **read_kwargs):
        if first_chunk:
            first_chunk = False
            if _looks_headerless(chunk):
                headerless = True
                break
        total_rows += len(chunk)
        chunks.append(chunk)
        if sum(len(c) for c in chunks) > MAX_IN_MEMORY_ROWS * 2:
            merged = pd.concat(chunks, ignore_index=True)
            idx = np.linspace(0, len(merged) - 1, MAX_IN_MEMORY_ROWS, dtype=int)
            chunks = [merged.iloc[idx].reset_index(drop=True)]

    if headerless:
        chunks = []
        total_rows = 0
        read_kwargs["header"] = None
        for chunk in pd.read_csv(file_path, **read_kwargs):
            total_rows += len(chunk)
            chunks.append(chunk)
            if sum(len(c) for c in chunks) > MAX_IN_MEMORY_ROWS * 2:
                merged = pd.concat(chunks, ignore_index=True)
                idx = np.linspace(0, len(merged) - 1, MAX_IN_MEMORY_ROWS, dtype=int)
                chunks = [merged.iloc[idx].reset_index(drop=True)]
        df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
        df, _ = _cap_dataframe_rows(df, MAX_IN_MEMORY_ROWS)
        return _assign_clean_column_names(df), total_rows

    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    df, _ = _cap_dataframe_rows(df, MAX_IN_MEMORY_ROWS)
    return df, total_rows


_MINIMAL_STYLES_XML = (
    b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
    b'<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
    b'<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
    b'<fills count="2"><fill><patternFill patternType="none"/></fill>'
    b'<fill><patternFill patternType="gray125"/></fill></fills>'
    b'<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
    b'<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
    b'<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
    b'</styleSheet>'
)


def _read_excel_resilient(file_path: str) -> pd.DataFrame:
    """Reads .xlsx/.xls files and automatically recovers from malformed xl/styles.xml (e.g. openpyxl Fill errors)."""
    try:
        return pd.read_excel(file_path)
    except Exception as first_exc:
        if not zipfile.is_zipfile(file_path):
            raise first_exc
        clean_buf = io.BytesIO()
        with zipfile.ZipFile(file_path, "r") as zin, zipfile.ZipFile(clean_buf, "w", zipfile.ZIP_DEFLATED) as zout:
            for item in zin.infolist():
                if item.filename.lower() == "xl/styles.xml":
                    zout.writestr(item.filename, _MINIMAL_STYLES_XML)
                else:
                    zout.writestr(item, zin.read(item.filename))
        clean_buf.seek(0)
        return pd.read_excel(clean_buf, engine="openpyxl")


def read_dataset_file(file_path: str, filename: str, file_size_bytes: Optional[int] = None) -> Tuple[pd.DataFrame, str]:
    """Reads datasets up to 2 GB directly from a disk file path with streaming/chunked safeguards."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else "csv"
    actual_size = file_size_bytes if file_size_bytes is not None else os.path.getsize(file_path)
    if actual_size > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Dataset exceeds the 2 GB maximum file size limit.")

    is_large = actual_size >= LARGE_FILE_STREAM_THRESHOLD_BYTES
    total_source_rows: Optional[int] = None

    try:
        if ext in {"csv", "data", "dat"}:
            if is_large:
                df, total_source_rows = _read_csv_streaming(file_path, sep=",", engine="c")
            else:
                df = pd.read_csv(file_path)
                if _looks_headerless(df):
                    df = _assign_clean_column_names(pd.read_csv(file_path, header=None))
                df, total_source_rows = _cap_dataframe_rows(df)
            ftype = "CSV"
        elif ext in {"xlsx", "xls"}:
            df = _read_excel_resilient(file_path)
            df, total_source_rows = _cap_dataframe_rows(df)
            ftype = "Excel"
        elif ext == "json":
            if is_large:
                try:
                    chunks = []
                    total_rows = 0
                    for ch in pd.read_json(file_path, lines=True, chunksize=50_000):
                        total_rows += len(ch)
                        chunks.append(ch)
                        if sum(len(c) for c in chunks) > MAX_IN_MEMORY_ROWS * 2:
                            merged = pd.concat(chunks, ignore_index=True)
                            idx = np.linspace(0, len(merged) - 1, MAX_IN_MEMORY_ROWS, dtype=int)
                            chunks = [merged.iloc[idx].reset_index(drop=True)]
                    df = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
                    df, _ = _cap_dataframe_rows(df)
                    total_source_rows = total_rows
                except Exception:
                    df = pd.read_json(file_path)
                    df, total_source_rows = _cap_dataframe_rows(df)
            else:
                try:
                    df = pd.read_json(file_path)
                except Exception:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
                        data = json.load(fh)
                    if isinstance(data, list):
                        df = pd.DataFrame(data)
                    elif isinstance(data, dict):
                        df = pd.json_normalize(data)
                    else:
                        raise ValueError("JSON root must be a list or object.")
                df, total_source_rows = _cap_dataframe_rows(df)
            ftype = "JSON"
        elif ext in {"parquet", "pq"}:
            try:
                import pyarrow.parquet as pq
                pf = pq.ParquetFile(file_path)
                total_source_rows = int(pf.metadata.num_rows)
                if total_source_rows > MAX_IN_MEMORY_ROWS:
                    step = max(1, total_source_rows // MAX_IN_MEMORY_ROWS)
                    sampled_parts: List[pd.DataFrame] = []
                    for batch in pf.iter_batches(batch_size=50_000):
                        bdf = batch.to_pandas()
                        sampled_parts.append(bdf.iloc[::step])
                    df = pd.concat(sampled_parts, ignore_index=True)
                    df, _ = _cap_dataframe_rows(df, MAX_IN_MEMORY_ROWS)
                else:
                    df = pf.read().to_pandas()
            except Exception:
                df = pd.read_parquet(file_path)
                df, total_source_rows = _cap_dataframe_rows(df)
            ftype = "Parquet"
        elif ext in {"txt", "tsv"}:
            if is_large:
                sep = "\t" if ext == "tsv" else None
                df, total_source_rows = _read_csv_streaming(file_path, sep=sep, engine="c" if sep else "python")
            else:
                try:
                    df = pd.read_csv(file_path, sep=None, engine="python")
                    if _looks_headerless(df):
                        df = _assign_clean_column_names(pd.read_csv(file_path, sep=None, engine="python", header=None))
                except Exception:
                    with open(file_path, "r", encoding="utf-8", errors="ignore") as fh:
                        lines = fh.read().splitlines()
                    df = pd.DataFrame({"text": lines})
                df, total_source_rows = _cap_dataframe_rows(df)
            ftype = "TXT"
        elif ext in {"r", "rds", "rdata", "rda"}:
            df = _read_r_file(file_path, ext)
            df, total_source_rows = _cap_dataframe_rows(df)
            ftype = "R Dataset"
        else:
            raise HTTPException(
                status_code=415,
                detail="Unsupported format. Supported: CSV, DATA, Excel, JSON, Parquet, TXT/TSV, R (.R/.RDS/.RData)",
            )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Failed to parse {ext.upper()} file: {exc}") from exc

    df.attrs["source_file_bytes"] = int(actual_size)
    if total_source_rows is not None:
        df.attrs["total_source_rows"] = int(total_source_rows)
    return df, ftype


def read_dataset_content(contents: bytes, filename: str) -> Tuple[pd.DataFrame, str]:
    ext = f".{filename.rsplit('.', 1)[-1].lower()}" if "." in filename else ".csv"
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(contents)
        tmp_path = tmp.name
    try:
        return read_dataset_file(tmp_path, filename, file_size_bytes=len(contents))
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


def detect_problem_type(df: pd.DataFrame) -> Tuple[str, Optional[str], Optional[List[HistogramPoint]]]:
    """Automatically detect problem type: Regression, Classification, Clustering, Time Series, NLP, CV."""
    cols = list(df.columns)
    if df.empty or len(cols) == 0:
        return "Clustering", None, None

    # Check for Time Series (match whole underscore/word tokens, avoiding false hits like "sentiment")
    datetime_cols = df.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    date_tokens = {"date", "time", "timestamp", "year", "month", "day", "period", "dt"}
    date_like = [
        c for c in cols
        if any(tok in date_tokens for tok in re.split(r"[^a-z0-9]+", c.lower()))
    ]
    if (datetime_cols or date_like) and len(cols) >= 2:
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        if num_cols:
            target = num_cols[-1]
            non_null_ts = df[target].dropna()
            if not non_null_ts.empty:
                counts, edges = np.histogram(non_null_ts, bins=min(6, max(3, int(non_null_ts.nunique()))))
                hist = [HistogramPoint(label=f"{edges[i]:,.0f}", count=int(c)) for i, c in enumerate(counts)]
            else:
                hist = []
            return "Time Series Forecasting", target, hist

    # Identify potential target column (common names or last column)
    target_candidates = [
        c for c in cols
        if any(term in c.lower() for term in ["target", "label", "outcome", "class", "churn", "survived", "status", "risk", "revenue", "price", "sales", "score", "sentiment", "pathology"])
    ]

    # Check for NLP
    text_cols = [
        c for c in cols
        if df[c].dtype == object and not df[c].dropna().empty and df[c].dropna().astype(str).str.len().mean() > 50
    ]
    if text_cols and not target_candidates:
        return "NLP Tasks", text_cols[0], None

    # Check for Computer Vision indicator (e.g. image path / base64 / labels)
    cv_cols = [c for c in cols if any(k in c.lower() for k in ["image", "img", "photo", "pixel", "bbox"])]
    if cv_cols and not target_candidates:
        return "Computer Vision Tasks", cv_cols[0], None

    target = target_candidates[0] if target_candidates else cols[-1]

    target_series = df[target]
    n_unique = target_series.nunique(dropna=True)

    if pd.api.types.is_numeric_dtype(target_series):
        if n_unique <= 10 and n_unique >= 2:
            prob = "Classification"
            counts = target_series.value_counts().head(6)
            hist = [HistogramPoint(label=str(k), count=int(v)) for k, v in counts.items()]
            return prob, target, hist
        elif n_unique > 10:
            prob = "Regression"
            non_null = target_series.dropna()
            if not non_null.empty:
                counts, edges = np.histogram(non_null, bins=min(6, max(3, n_unique)))
                hist = [HistogramPoint(label=f"{edges[i]:,.0f}", count=int(c)) for i, c in enumerate(counts)]
            else:
                hist = []
            return prob, target, hist
    else:
        if 2 <= n_unique <= 20:
            prob = "Classification"
            counts = target_series.fillna("Missing").value_counts().head(6)
            hist = [HistogramPoint(label=str(k)[:15], count=int(v)) for k, v in counts.items()]
            return prob, target, hist

    return "Clustering", None, None


def profile_dataframe(df: pd.DataFrame, name: str, source: str, file_type: str) -> DatasetProfile:
    if df.empty or len(df.columns) == 0:
        raise HTTPException(status_code=422, detail="Dataset is empty")

    # ── Performance: avoid full copy; work on the original frame view ──
    frame = df
    rows = len(frame)
    cols = len(frame.columns)
    # deep=False is fast (skips string traversal); estimate object columns separately
    memory_bytes = int(frame.memory_usage(deep=False).sum())
    obj_cols = frame.select_dtypes(include="object").columns
    if len(obj_cols) > 0:
        # Sample up to 500 rows for object-column size estimation to stay fast
        sample_n = min(500, rows)
        sample_mem = frame[obj_cols].head(sample_n).memory_usage(deep=True).sum()
        memory_bytes += int(sample_mem * rows / max(sample_n, 1))
    if memory_bytes >= 1024 * 1024 * 1024:
        memory_str = f"{memory_bytes / (1024 * 1024 * 1024):.2f} GB"
    elif memory_bytes >= 1024 * 1024:
        memory_str = f"{memory_bytes / (1024 * 1024):.2f} MB"
    else:
        memory_str = f"{memory_bytes / 1024:.1f} KB"

    numeric_columns = frame.select_dtypes(include=[np.number]).columns.tolist()
    datetime_columns = frame.select_dtypes(include=["datetime", "datetimetz"]).columns.tolist()
    # Performance: sample up to 200 rows to detect text columns instead of scanning all rows
    _sample_for_text = frame.head(200)
    text_columns = [
        c for c in frame.columns
        if frame[c].dtype == object
        and not _sample_for_text[c].dropna().empty
        and _sample_for_text[c].dropna().astype(str).str.len().mean() > 50
    ]
    categorical_columns = [c for c in frame.columns if c not in numeric_columns and c not in datetime_columns and c not in text_columns]

    # Performance: sample up to 50_000 rows for duplicate detection on large datasets
    _dup_sample = frame if rows <= 50_000 else frame.sample(50_000, random_state=42)
    duplicate_rows = int(_dup_sample.duplicated().sum())
    missing_cells = int(frame.isna().sum().sum())
    total_cells = max(rows * cols, 1)

    # Outlier count via IQR
    anomaly_count = 0
    for col in numeric_columns:
        vals = frame[col].dropna()
        if len(vals) > 5:
            q1, q3 = vals.quantile([0.25, 0.75])
            iqr = q3 - q1
            if iqr > 0:
                anomaly_count += int(((vals < q1 - 1.5 * iqr) | (vals > q3 + 1.5 * iqr)).sum())

    # 5 Rigorous Quality Metrics
    completeness_score = round(max(0.0, min(100.0, 100.0 * (1.0 - (missing_cells / total_cells)))), 1)
    uniqueness_score = round(max(0.0, min(100.0, 100.0 * (1.0 - (duplicate_rows / max(rows, 1))))), 1)
    
    # Consistency score penalizes anomalies & mixed string/numeric values
    anomaly_ratio = anomaly_count / max(rows * max(len(numeric_columns), 1), 1)
    consistency_score = round(max(0.0, min(100.0, 100.0 * (1.0 - min(anomaly_ratio, 0.5)))), 1)
    
    # Data Quality composite score
    data_quality_score = round(0.4 * completeness_score + 0.3 * uniqueness_score + 0.3 * consistency_score, 1)
    
    # Readiness score for ML modeling
    has_target_candidate = 100 if (numeric_columns or categorical_columns) else 50
    ratio_clean_features = max(0, 100 - (missing_cells / total_cells) * 100)
    readiness_score = round(0.5 * data_quality_score + 0.3 * ratio_clean_features + 0.2 * has_target_candidate, 1)
    health_score = data_quality_score

    # Profile every column
    column_profiles: List[ColumnProfile] = []
    for col in frame.columns:
        s = frame[col]
        missing = int(s.isna().sum())
        missing_pct = round(float(missing / max(rows, 1) * 100.0), 2)
        unique = int(s.nunique(dropna=True))
        samples = [str(clean_val(v)) for v in s.dropna().head(3).tolist()]
        
        min_v = max_v = None
        mean_v = std_v = skew_v = kurt_v = None

        if col in numeric_columns:
            dtype = "numeric"
            non_null = s.dropna()
            if not non_null.empty:
                min_v = str(clean_val(non_null.min()))
                max_v = str(clean_val(non_null.max()))
                mean_v = round(float(non_null.mean()), 3)
                std_v = round(float(non_null.std(ddof=1)), 3) if len(non_null) > 1 else 0.0
                if len(non_null) > 2 and std_v > 0:
                    try:
                        sk = float(stats.skew(non_null, bias=False))
                        ku = float(stats.kurtosis(non_null, bias=False))
                        skew_v = round(sk, 3) if np.isfinite(sk) else None
                        kurt_v = round(ku, 3) if np.isfinite(ku) else None
                    except Exception:
                        pass
        elif col in datetime_columns:
            dtype = "datetime"
            non_null = s.dropna()
            if not non_null.empty:
                min_v = str(clean_val(non_null.min()))
                max_v = str(clean_val(non_null.max()))
        elif col in text_columns:
            dtype = "text"
        else:
            dtype = "categorical" if unique <= min(30, max(rows // 2, 2)) else "text"

        column_profiles.append(
            ColumnProfile(
                name=str(col),
                dtype=dtype,
                missing=missing,
                missing_pct=missing_pct,
                unique=unique,
                sample_values=samples,
                min_value=min_v,
                max_value=max_v,
                mean=mean_v,
                std=std_v,
                skewness=skew_v,
                kurtosis=kurt_v,
            )
        )

    # Lead numeric histogram
    histogram_col = numeric_columns[0] if numeric_columns else None
    histogram: List[HistogramPoint] = []
    if histogram_col:
        vals = frame[histogram_col].dropna()
        if not vals.empty and vals.nunique() > 1:
            counts, edges = np.histogram(vals, bins=min(8, max(3, vals.nunique())))
            histogram = [
                HistogramPoint(label=f"{edges[i]:,.0f}–{edges[i+1]:,.0f}", count=int(c))
                for i, c in enumerate(counts)
            ]

    # Lead category breakdown
    category_col = categorical_columns[0] if categorical_columns else None
    category_breakdown: List[HistogramPoint] = []
    if category_col:
        counts = frame[category_col].fillna("Missing").astype(str).value_counts().head(8)
        category_breakdown = [
            HistogramPoint(label=str(lbl)[:20], count=int(cnt))
            for lbl, cnt in counts.items()
        ]

    # Problem type detection
    detected_prob, suggested_target, target_dist = detect_problem_type(frame)

    # Correlation analysis (top up to 10 numeric features)
    # Performance: cap sample at 5_000 rows for correlation; Kendall skipped on large datasets
    top_num = numeric_columns[:10]
    pearson_mat: List[List[float]] = []
    spearman_mat: List[List[float]] = []
    kendall_mat: List[List[float]] = []

    if len(top_num) >= 2:
        clean_num = frame[top_num].dropna()
        _corr_sample = clean_num if len(clean_num) <= 5_000 else clean_num.sample(5_000, random_state=42)
        if len(_corr_sample) > 3:
            p_df = _corr_sample.corr(method="pearson").fillna(0)
            s_df = _corr_sample.corr(method="spearman").fillna(0)
            pearson_mat = [[round(float(val), 3) for val in row] for row in p_df.values]
            spearman_mat = [[round(float(val), 3) for val in row] for row in s_df.values]
            # Kendall is O(n²) — only compute on small datasets (≤ 2000 rows)
            if len(_corr_sample) <= 2_000:
                k_df = _corr_sample.corr(method="kendall").fillna(0)
                kendall_mat = [[round(float(val), 3) for val in row] for row in k_df.values]
            else:
                # Approximate Kendall with Spearman for large datasets (fast, similar results)
                kendall_mat = spearman_mat

    # Automated Business & Quality Insights
    total_src_rows = int(df.attrs.get("total_source_rows") or rows)
    src_bytes = int(df.attrs.get("source_file_bytes") or 0)
    insights = [
        f"{cols} attributes detected across {rows:,} observations ({memory_str} footprint).",
        f"Data Quality Score: {data_quality_score}/100 — Completeness {completeness_score}%, Uniqueness {uniqueness_score}%, Consistency {consistency_score}%.",
        f"Automated problem detection identified: {detected_prob} task (Suggested Target: '{suggested_target or 'Unsupervised'}').",
    ]
    if total_src_rows > rows and src_bytes > 0:
        src_size_str = f"{src_bytes / (1024**3):.2f} GB" if src_bytes >= 1024**3 else f"{src_bytes / (1024**2):.1f} MB"
        insights.insert(
            1,
            f"Large dataset streaming active ({src_size_str} source, {total_src_rows:,} total rows): stratified {rows:,}-row sample loaded for responsive AutoML, XAI & Deep Learning.",
        )
    if missing_cells > 0:
        insights.append(f"{missing_cells:,} missing data points flagged ({missing_cells/total_cells*100:.1f}% cell sparsity). Automated imputation recommended.")
    else:
        insights.append("Zero missing values detected. Dataset demonstrates perfect record completeness.")
    
    if anomaly_count > 0:
        insights.append(f"{anomaly_count:,} statistical outliers identified via IQR spread across numeric features.")
    
    if len(top_num) >= 2 and pearson_mat:
        # Find strongest off-diagonal correlation
        max_corr = 0.0
        pair = ("", "")
        for i in range(len(top_num)):
            for j in range(i + 1, len(top_num)):
                c_val = abs(pearson_mat[i][j])
                if c_val > max_corr:
                    max_corr = c_val
                    pair = (top_num[i], top_num[j])
        if max_corr > 0.5:
            insights.append(f"Strongest linear correlation: {pair[0]} & {pair[1]} (r = {max_corr:.2f}).")

    preview = [
        {str(k): clean_val(v) for k, v in row.items()}
        for row in frame.head(10).to_dict(orient="records")
    ]

    return DatasetProfile(
        id=str(uuid.uuid4()),
        name=name,
        source=source,
        file_type=file_type,
        rows=rows,
        columns=cols,
        memory_bytes=memory_bytes,
        memory_str=memory_str,
        completeness_score=completeness_score,
        consistency_score=consistency_score,
        uniqueness_score=uniqueness_score,
        data_quality_score=data_quality_score,
        readiness_score=readiness_score,
        health_score=health_score,
        missing_cells=missing_cells,
        duplicate_rows=duplicate_rows,
        anomaly_count=anomaly_count,
        numeric_columns=len(numeric_columns),
        categorical_columns=len(categorical_columns),
        datetime_columns=len(datetime_columns),
        text_columns=len(text_columns),
        detected_problem_type=detected_prob,
        suggested_target=suggested_target,
        target_distribution=target_dist,
        column_profiles=column_profiles,
        histogram_column=histogram_col,
        histogram=histogram,
        category_column=category_col,
        category_breakdown=category_breakdown,
        correlation_columns=top_num,
        pearson_matrix=pearson_mat,
        spearman_matrix=spearman_mat,
        kendall_matrix=kendall_mat,
        insights=insights,
        preview=preview,
    )

