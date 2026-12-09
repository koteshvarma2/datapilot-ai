from concurrent.futures import ThreadPoolExecutor
import io
from typing import Any, Dict, List, Optional
from xml.sax.saxutils import escape
import pandas as pd
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import (
    HRFlowable,
    Image as RLImage,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)
from services.pdf_chart_renderer import render_dl_loss_curve_png, render_viz_chart_png


def _safe(val: Any, max_len: Optional[int] = None) -> str:
    """Safely converts values to XML-escaped strings for ReportLab Paragraphs."""
    text = "—" if val is None else str(val)
    if max_len is not None and len(text) > max_len:
        text = text[: max_len - 1] + "…"
    return escape(text)


def _cell(val: Any, style: ParagraphStyle, max_len: Optional[int] = None) -> Paragraph:
    return Paragraph(_safe(val, max_len=max_len), style)


def _styled_table(
    rows: List[List[Any]],
    col_widths: List[float],
    header_bg: colors.Color,
    center_cols: Optional[List[int]] = None,
) -> Table:
    table = Table(rows, colWidths=col_widths, repeatRows=1)
    style_cmds: List[Any] = [
        ("BACKGROUND", (0, 0), (-1, 0), header_bg),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("BOX", (0, 0), (-1, -1), 0.75, header_bg),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f8fafc")]),
    ]
    for col_idx in center_cols or []:
        style_cmds.append(("ALIGN", (col_idx, 0), (col_idx, -1), "CENTER"))
    table.setStyle(TableStyle(style_cmds))
    return table


def _build_pdf_styles() -> Dict[str, Any]:
    """Builds shared palette colors and ReportLab ParagraphStyles."""
    styles = getSampleStyleSheet()
    primary_color = colors.HexColor("#0f172a")
    accent_cyan = colors.HexColor("#0891b2")
    slate_dark = colors.HexColor("#1e293b")
    text_dark = colors.HexColor("#0f172a")
    text_muted = colors.HexColor("#475569")

    return {
        "primary": primary_color,
        "accent": accent_cyan,
        "slate": slate_dark,
        "title": ParagraphStyle(
            "DocTitle",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=primary_color,
        ),
        "subtitle": ParagraphStyle(
            "DocSubtitle",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=text_muted,
        ),
        "h1": ParagraphStyle(
            "SectionH1",
            parent=styles["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=12.5,
            leading=16,
            textColor=primary_color,
            spaceBefore=12,
            spaceAfter=5,
        ),
        "h2": ParagraphStyle(
            "SectionH2",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=9.5,
            leading=13,
            textColor=accent_cyan,
            spaceBefore=6,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "DocBody",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=12,
            textColor=text_dark,
        ),
        "cell": ParagraphStyle(
            "DocCell",
            parent=styles["Normal"],
            fontName="Helvetica",
            fontSize=7.5,
            leading=10,
            textColor=text_dark,
        ),
        "hdr_cell": ParagraphStyle(
            "DocHeaderCell",
            parent=styles["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.5,
            leading=10,
            textColor=colors.white,
        ),
        "mono": ParagraphStyle(
            "DocMono",
            parent=styles["Normal"],
            fontName="Courier",
            fontSize=7.5,
            leading=10.5,
            textColor=slate_dark,
        ),
    }


def _format_num(val: Any) -> str:
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return f"{val:,}"
    if isinstance(val, float):
        return f"{val:.3f}".rstrip("0").rstrip(".") if abs(val) < 100 else f"{val:,.2f}"
    return str(val)


def _summarize_chart_payload(chart_key: str, chart_obj: Any) -> str:
    """Formats a single visualization chart's computed results into concise human-readable findings."""
    if not isinstance(chart_obj, dict):
        return str(chart_obj)

    if isinstance(chart_obj.get("stats"), dict):
        st = chart_obj["stats"]
        return ", ".join(f"{k}={_format_num(v)}" for k, v in st.items())
    if "matrix" in chart_obj and "columns" in chart_obj:
        cols = chart_obj.get("columns") or []
        mat = chart_obj.get("matrix") or []
        pairs: List[str] = []
        for r_i, row_vals in enumerate(mat):
            if isinstance(row_vals, list):
                for c_i in range(r_i + 1, min(len(row_vals), len(cols))):
                    v = row_vals[c_i]
                    if isinstance(v, (int, float)):
                        pairs.append(f"{cols[r_i]}~{cols[c_i]}={v:.2f}")
        return f"Correlations ({len(cols)} dims): " + ", ".join(pairs[:5]) if pairs else f"Matrix ({len(cols)} dims)"
    if isinstance(chart_obj.get("records"), list):
        feats = chart_obj.get("features") or []
        recs = chart_obj["records"]
        sample_vals = recs[0].get("values", []) if recs and isinstance(recs[0], dict) else []
        preview = ", ".join(f"{feats[i]}={_format_num(sample_vals[i])}" for i in range(min(3, len(feats), len(sample_vals))))
        return f"{len(recs)} profiles x {len(feats)} features" + (f" (Rec-1: {preview})" if preview else "")
    if isinstance(chart_obj.get("stages"), list):
        return "; ".join(f"{s.get('stage', '?')}: {_format_num(s.get('count', s.get('value', 0)))}" for s in chart_obj["stages"][:5])
    if isinstance(chart_obj.get("links"), list):
        return "; ".join(f"{l.get('source', '?')}→{l.get('target', '?')} ({_format_num(l.get('value', 0))})" for l in chart_obj["links"][:4])
    if isinstance(chart_obj.get("steps"), list):
        return "; ".join(f"{s.get('step', s.get('name', '?'))}: {_format_num(s.get('delta', s.get('value', 0)))}" for s in chart_obj["steps"][:6])
    if isinstance(chart_obj.get("kpis"), list):
        return "; ".join(
            f"{k.get('metric', '?')}: {k.get('value', '?')} ({k.get('trend', '')})"
            for k in chart_obj["kpis"][:4]
            if isinstance(k, dict)
        )
    if isinstance(chart_obj.get("kpis"), dict):
        return ", ".join(f"{k}={_format_num(v)}" for k, v in chart_obj["kpis"].items())
    if "total_volume" in chart_obj:
        return f"Total={_format_num(chart_obj.get('total_volume'))}, Mean={_format_num(chart_obj.get('mean_transaction'))}, Top 10% Yield={_format_num(chart_obj.get('top_decile_yield'))}"
    if isinstance(chart_obj.get("segments"), list):
        return "; ".join(
            f"{s.get('tier', s.get('segment', '?'))}: {s.get('share', s.get('share_pct', s.get('avg_score', '?')))}"
            for s in chart_obj["segments"][:5]
        )
    if isinstance(chart_obj.get("forecast"), list):
        fc = chart_obj["forecast"]
        return "; ".join(
            f"{p.get('horizon', p.get('step', '?'))}: {_format_num(p.get('predicted', p.get('forecast')))} "
            f"[{_format_num(p.get('ci_lower', p.get('lower')))}..{_format_num(p.get('ci_upper', p.get('upper')))}]"
            for p in fc[:4]
        )
    if isinstance(chart_obj.get("points"), list):
        pts = chart_obj["points"]
        return f"{len(pts)} geo coordinates; lead location=({pts[0].get('lat')}, {pts[0].get('lon')}), intensity={_format_num(pts[0].get('intensity', 0))}" if pts else "0 geo points"
    if isinstance(chart_obj.get("regions"), list):
        return "; ".join(
            f"{r.get('country', r.get('region', '?'))}: {_format_num(r.get('value', r.get('density_index', 0)))} ({r.get('density', r.get('records', ''))})"
            for r in chart_obj["regions"][:5]
        )
    if "top_market" in chart_obj:
        return f"Top Market={chart_obj.get('top_market')}, Highest Growth={chart_obj.get('highest_growth_territory')}, Coverage={chart_obj.get('coverage_index')}"

    data = chart_obj.get("data")
    if isinstance(data, list) and data and isinstance(data[0], dict):
        parts: List[str] = []
        for item in data[:4]:
            lbl = (
                item.get("bin")
                or item.get("range")
                or item.get("category")
                or item.get("name")
                or item.get("group")
                or item.get("metric")
                or item.get("parent")
                or item.get("lag")
                or item.get("midpoint")
                or item.get("theoretical")
                or item.get("step")
                or item.get("t")
                or item.get("index")
                or item.get("point")
                or item.get("x")
            )
            val = next(
                (
                    item[k]
                    for k in (
                        "size",
                        "count",
                        "value",
                        "observed",
                        "ewma",
                        "median",
                        "mean",
                        "score",
                        "y",
                        "autocorr",
                        "density",
                        "kde",
                        "percentile",
                        "trend",
                        "rolling_mean",
                        "first_half",
                        "actual",
                        "seasonal_component",
                        "primary",
                        "val",
                    )
                    if k in item
                ),
                None,
            )
            if lbl is not None and val is not None:
                parts.append(f"{lbl}: {_format_num(val)}")
            else:
                sub = [f"{k}={_format_num(v)}" for k, v in list(item.items())[:2]]
                parts.append(" / ".join(sub))
        suffix = f" (+{len(data) - 4} more)" if len(data) > 4 else ""
        return f"({len(data)} pts) " + "; ".join(parts) + suffix

    return f"Chart '{chart_key}' rendered."


def _bytes_png_flowable(png_bytes: Optional[bytes], max_width: float = 248.0, max_height: float = 148.0) -> Optional[RLImage]:
    if not png_bytes:
        return None
    try:
        with PILImage.open(io.BytesIO(png_bytes)) as pil_img:
            orig_w, orig_h = pil_img.size
        if orig_w <= 0 or orig_h <= 0:
            return None
        scale = min(max_width / float(orig_w), max_height / float(orig_h))
        return RLImage(io.BytesIO(png_bytes), width=orig_w * scale, height=orig_h * scale)
    except Exception:
        return None


def _append_visualizations_story(
    story: List[Any],
    viz_full: Dict[str, Any],
    viz_summary: Dict[str, Any],
    ctx: Dict[str, Any],
) -> None:
    """Renders Section 6: Autonomous Multi-Paradigm Visual Analytics with coloured charts one by one."""
    story.append(Paragraph("6. Autonomous Multi-Paradigm Visual Analytics (Coloured Charts & Results One-by-One)", ctx["h1"]))

    def hdr(labels: List[str]) -> List[Paragraph]:
        return [Paragraph(_safe(lbl), ctx["hdr_cell"]) for lbl in labels]

    if viz_summary:
        v_rows = [hdr(["Paradigm Category", "Charts", "Included Visual Analytics Modules"])]
        for cat_key, info in viz_summary.items():
            titles = ", ".join(info.get("titles", []))
            v_rows.append([
                _cell(cat_key.title(), ctx["cell"]),
                _cell(str(info.get("count", 0)), ctx["cell"]),
                _cell(titles or "Default projections", ctx["cell"]),
            ])
        story.append(_styled_table(v_rows, [105, 55, 376], ctx["primary"], center_cols=[1]))
        story.append(Spacer(1, 6))

    category_order = [
        ("basic", "6.1 Basic Statistical & Distribution Visualizations"),
        ("advanced", "6.2 Advanced Multivariate, Density & Hierarchy Visualizations"),
        ("business", "6.3 Business, Financial & KPI Strategy Visualizations"),
        ("timeseries", "6.4 Time Series Trend, Volatility, ACF & 10-Step Forecast"),
        ("geospatial", "6.5 Geospatial & Territory Intelligence Visualizations"),
    ]
    for cat_key, cat_heading in category_order:
        cat_charts = viz_full.get(cat_key) or {}
        if not isinstance(cat_charts, dict) or not cat_charts:
            continue
        story.append(Paragraph(cat_heading, ctx["h2"]))

        chart_items = list(cat_charts.items())
        with ThreadPoolExecutor(max_workers=4) as pool:
            rendered_pngs = list(
                pool.map(
                    lambda item: render_viz_chart_png(
                        item[0], item[1] if isinstance(item[1], dict) else {}
                    ),
                    chart_items,
                )
            )

        chart_cells: List[List[Any]] = []
        for idx, ((chart_id, chart_payload), png_bytes) in enumerate(zip(chart_items, rendered_pngs), start=1):
            title = chart_payload.get("title", chart_id) if isinstance(chart_payload, dict) else chart_id
            finding = _summarize_chart_payload(chart_id, chart_payload)
            img_flow = _bytes_png_flowable(png_bytes, max_width=246.0, max_height=144.0)
            cell_content: List[Any] = [
                Paragraph(f"<b>{idx}. {_safe(title, 60)}</b>", ctx["cell"]),
                Spacer(1, 2),
            ]
            if img_flow is not None:
                cell_content.append(img_flow)
                cell_content.append(Spacer(1, 2))
            cell_content.append(Paragraph(_safe(finding, 180), ctx["cell"]))
            chart_cells.append(cell_content)

        grid_rows: List[List[Any]] = []
        for pos in range(0, len(chart_cells), 2):
            left_cell = chart_cells[pos]
            right_cell = chart_cells[pos + 1] if (pos + 1) < len(chart_cells) else [Paragraph("", ctx["cell"])]
            grid_rows.append([left_cell, right_cell])

        chart_grid = Table(grid_rows, colWidths=[268, 268])
        chart_grid.setStyle(
            TableStyle([
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ])
        )
        story.append(chart_grid)
        story.append(Spacer(1, 6))


def _append_tabular_dl_story(
    story: List[Any],
    dl_data: Dict[str, Any],
    ctx: Dict[str, Any],
) -> None:
    """Appends PyTorch Tabular Deep Learning architecture benchmarks, loss curves, and Autoencoder anomaly detection."""
    if not dl_data:
        return

    body_style = ctx["body"]
    h2_style = ctx["h2"]
    cell_style = ctx["cell"]
    hdr_cell_style = ctx["hdr_cell"]
    primary_color = ctx["primary"]
    slate_dark = ctx["slate"]

    def hdr(labels: List[str]) -> List[Paragraph]:
        return [Paragraph(_safe(lbl), hdr_cell_style) for lbl in labels]

    hp = dl_data.get("hyperparameters") or {}
    story.append(Paragraph("PyTorch Tabular Deep Learning (TabularMLP, TabularResNet & Autoencoder)", h2_style))
    story.append(
        Paragraph(
            f"Framework: <b>{_safe(dl_data.get('framework', 'PyTorch'))}</b> | "
            f"Task: <b>{_safe(dl_data.get('problem_type', 'Classification'))}</b> | "
            f"Target: <b>{_safe(dl_data.get('target_column', 'N/A'))}</b> | "
            f"Best Supervised Net: <b>{_safe(dl_data.get('best_architecture', 'TabularResNet'))}</b> | "
            f"Config: {hp.get('epochs', 35)} epochs, width={hp.get('hidden_dim', 64)}, lr={hp.get('learning_rate', 0.005)}, dropout={hp.get('dropout', 0.15)}.",
            body_style,
        )
    )
    story.append(Spacer(1, 5))

    archs = dl_data.get("architecture_comparison") or []
    if archs:
        a_rows = [hdr(["Architecture", "Paradigm", "Params", "Primary Metric", "Final Val Loss", "Train Time"])]
        for item in archs:
            a_rows.append([
                _cell(item.get("architecture"), cell_style),
                _cell(item.get("paradigm"), cell_style),
                _cell(f"{int(item.get('parameters', 0)):,}", cell_style),
                _cell(f"{item.get('primary_metric_name')}: {item.get('primary_metric_value')}", cell_style),
                _cell(f"{item.get('final_val_loss', 0):.4f}", cell_style),
                _cell(f"{item.get('training_time_ms', 0):.1f}ms", cell_style),
            ])
        story.append(_styled_table(a_rows, [98, 128, 56, 118, 74, 74], primary_color, center_cols=[2, 4, 5]))
        story.append(Spacer(1, 6))

    loss_png = render_dl_loss_curve_png(dl_data)
    loss_img = _bytes_png_flowable(loss_png, max_width=430.0, max_height=185.0)
    if loss_img is not None:
        story.append(loss_img)
        story.append(Spacer(1, 6))

    anom = dl_data.get("anomaly_detection") or {}
    if anom:
        story.append(
            Paragraph(
                f"Autoencoder Anomaly Detection: Threshold (95th pct MSE) = <b>{anom.get('threshold', 0)}</b> | "
                f"Flagged Anomalies = <b>{anom.get('flagged_count', 0)} / {anom.get('total_evaluated', 0)} "
                f"({anom.get('anomaly_rate_pct', 0)}%)</b> | "
                f"Recon R2 = <b>{anom.get('recon_r2', 0)}</b> | "
                f"Latent Dim = <b>{anom.get('latent_dim', 2)}</b>.",
                body_style,
            )
        )
        story.append(Spacer(1, 5))


def generate_enterprise_pdf_report(
    profile_dict: Dict[str, Any],
    automl_dict: Optional[Dict[str, Any]] = None,
    insights_list: Optional[List[Dict[str, Any]]] = None,
    full_results: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Generates a complete step-by-step PDF report covering all 10 platform modules."""
    full_results = full_results or {}
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=32,
        leftMargin=32,
        topMargin=32,
        bottomMargin=32,
    )

    ctx = _build_pdf_styles()
    primary_color = ctx["primary"]
    accent_cyan = ctx["accent"]
    slate_dark = ctx["slate"]
    title_style = ctx["title"]
    subtitle_style = ctx["subtitle"]
    h1_style = ctx["h1"]
    h2_style = ctx["h2"]
    body_style = ctx["body"]
    cell_style = ctx["cell"]
    header_cell_style = ctx["hdr_cell"]
    mono_style = ctx["mono"]

    def hdr_row(labels: List[str]) -> List[Paragraph]:
        return [Paragraph(_safe(lbl), header_cell_style) for lbl in labels]

    story: List[Any] = []
    dataset_name = _safe(profile_dict.get("name", "Dataset"))
    generated_ts = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S UTC")

    # ==========================================================
    # HEADER BANNER
    # ==========================================================
    story.append(Paragraph("DATAPILOT AI // COMPLETE ONE-BY-ONE RESULTS REPORT", title_style))
    story.append(
        Paragraph(
            f"Dataset: <b>{dataset_name}</b> | Source: <b>{_safe(profile_dict.get('source', 'Workspace'))}</b> ({_safe(profile_dict.get('file_type', 'CSV'))}) | Generated: {generated_ts}",
            subtitle_style,
        )
    )
    story.append(HRFlowable(width="100%", thickness=2, color=accent_cyan, spaceBefore=6, spaceAfter=10))

    # ==========================================================
    # SECTION 1: EXECUTIVE SUMMARY & DATA HEALTH SCORECARDS
    # ==========================================================
    story.append(Paragraph("1. Ingest Summary & Data Quality Scorecards", h1_style))
    story.append(
        Paragraph(
            f"Analyzed <b>{profile_dict.get('rows', 0):,} rows</b> across <b>{profile_dict.get('columns', 0)} columns</b> "
            f"(Memory: <b>{_safe(profile_dict.get('memory_str', '0 KB'))}</b>). "
            f"Detected Task: <b>{_safe(profile_dict.get('detected_problem_type', 'Classification'))}</b> | "
            f"Suggested Target: <b>{_safe(profile_dict.get('suggested_target', 'N/A'))}</b>. "
            f"Missing Cells: <b>{profile_dict.get('missing_cells', 0):,}</b> | "
            f"Duplicates: <b>{profile_dict.get('duplicate_rows', 0):,}</b> | "
            f"IQR Outliers: <b>{profile_dict.get('anomaly_count', 0):,}</b>.",
            body_style,
        )
    )
    story.append(Spacer(1, 6))

    scorecard_data = [
        hdr_row(["Data Quality", "Completeness", "Uniqueness", "Consistency", "ML Readiness"]),
        [
            _cell(f"{profile_dict.get('data_quality_score', 0)}%", body_style),
            _cell(f"{profile_dict.get('completeness_score', 0)}%", body_style),
            _cell(f"{profile_dict.get('uniqueness_score', 0)}%", body_style),
            _cell(f"{profile_dict.get('consistency_score', 0)}%", body_style),
            _cell(f"{profile_dict.get('readiness_score', 0)}%", body_style),
        ],
    ]
    story.append(_styled_table(scorecard_data, [109.6] * 5, primary_color, center_cols=[0, 1, 2, 3, 4]))

    profile_insights = profile_dict.get("insights", [])
    if profile_insights:
        story.append(Spacer(1, 5))
        for item in profile_insights:
            story.append(Paragraph(f"• {_safe(item)}", body_style))

    target_dist = profile_dict.get("target_distribution") or []
    if target_dist:
        story.append(Paragraph("Target Variable Distribution", h2_style))
        td_rows = [hdr_row(["Class / Bin", "Record Count"])]
        for pt in target_dist[:12]:
            td_rows.append([_cell(pt.get("label"), cell_style), _cell(f"{pt.get('count', 0):,}", cell_style)])
        story.append(_styled_table(td_rows, [320, 228], slate_dark, center_cols=[1]))

    story.append(Spacer(1, 10))

    # ==========================================================
    # SECTION 2: COMPLETE COLUMN SCHEMA PROFILE
    # ==========================================================
    story.append(Paragraph("2. Automated Column Schema Profile (All Fields)", h1_style))
    col_profiles = profile_dict.get("column_profiles", [])
    if col_profiles:
        schema_rows = [hdr_row(["Column Name", "Dtype", "Missing", "Unique", "Mean", "Std Dev", "Bounds [Min .. Max]"])]
        for col in col_profiles:
            bounds = f"[{col.get('min_value', '—')} .. {col.get('max_value', '—')}]" if col.get("min_value") is not None else "—"
            mean_str = f"{col['mean']:.3f}" if col.get("mean") is not None else "—"
            std_str = f"{col['std']:.3f}" if col.get("std") is not None else "—"
            schema_rows.append([
                _cell(col.get("name"), cell_style, 24),
                _cell(col.get("dtype"), cell_style),
                _cell(f"{col.get('missing', 0)} ({col.get('missing_pct', 0)}%)", cell_style),
                _cell(f"{col.get('unique', 0):,}", cell_style),
                _cell(mean_str, cell_style),
                _cell(std_str, cell_style),
                _cell(bounds, cell_style, 26),
            ])
        story.append(_styled_table(schema_rows, [112, 62, 68, 52, 56, 56, 142], slate_dark, center_cols=[3, 4, 5]))
    else:
        story.append(Paragraph("No column profile metadata available.", body_style))

    # ==========================================================
    # SECTION 3: RAW DATA PREVIEW (FIRST 5 & LAST 5 RECORDS)
    # ==========================================================
    first_5 = full_results.get("preview_first_5") or []
    last_5 = full_results.get("preview_last_5") or []
    fallback_preview = profile_dict.get("preview") or []

    if not first_5 and fallback_preview:
        first_5 = [{"_row_num": i + 1, **r} for i, r in enumerate(fallback_preview[:5])]
        if len(fallback_preview) > 5:
            start_idx = max(5, len(fallback_preview) - 5)
            last_5 = [{"_row_num": start_idx + i + 1, **r} for i, r in enumerate(fallback_preview[start_idx:])]

    combined_preview = first_5 + last_5
    if combined_preview:
        story.append(
            Paragraph(
                f"3. Dataset Sample Preview (First {len(first_5)} & Last {len(last_5)} Records)"
                if last_5
                else f"3. Dataset Sample Preview (First {len(first_5)} Records)",
                h1_style,
            )
        )
        preview_cols = [k for k in combined_preview[0].keys() if k != "_row_num"][:6]
        row_col_w = 34.0
        col_w = (548.0 - row_col_w) / max(1, len(preview_cols))
        p_table = [hdr_row(["Row #"] + [c[:26] for c in preview_cols])]
        for row in combined_preview:
            row_label = f"#{row.get('_row_num', '—')}"
            p_table.append([_cell(row_label, cell_style, 10)] + [_cell(row.get(c, "—"), cell_style, 18) for c in preview_cols])
        story.append(_styled_table(p_table, [row_col_w] + [col_w] * len(preview_cols), slate_dark, center_cols=[0]))

    # ==========================================================
    # SECTION 4: DESCRIPTIVE STATISTICS MOMENTS
    # ==========================================================
    desc_stats = full_results.get("descriptive_statistics") or []
    story.append(Paragraph("4. Descriptive Statistical Moments (Numeric Fields)", h1_style))
    if desc_stats:
        stat_rows = [hdr_row(["Column", "Count", "Mean", "Median", "Std Dev", "Skew", "Kurtosis", "Min / Max"])]
        for s in desc_stats:
            stat_rows.append([
                _cell(s.get("column"), cell_style, 20),
                _cell(f"{s.get('count', 0):,}", cell_style),
                _cell(s.get("mean"), cell_style),
                _cell(s.get("median"), cell_style),
                _cell(s.get("std_dev"), cell_style),
                _cell(s.get("skewness"), cell_style),
                _cell(s.get("kurtosis"), cell_style),
                _cell(f"{s.get('min_val')} / {s.get('max_val')}", cell_style, 20),
            ])
        story.append(_styled_table(stat_rows, [95, 48, 60, 60, 60, 48, 52, 125], primary_color, center_cols=[1, 2, 3, 4, 5, 6]))
    else:
        story.append(Paragraph("No numeric columns with >= 2 values for descriptive moments.", body_style))

    # ==========================================================
    # SECTION 5: HYPOTHESIS TESTS & CORRELATION HIGHLIGHTS
    # ==========================================================
    hyp_tests = full_results.get("hypothesis_tests") or []
    story.append(Paragraph("5. Inferential Hypothesis Tests & Correlations", h1_style))
    if hyp_tests:
        h_rows = [hdr_row(["Test Method", "Variables Tested", "Statistic", "p-value", "Verdict", "Conclusion"])]
        for ht in hyp_tests:
            verdict = "Significant" if ht.get("is_significant") else "Not Significant"
            h_rows.append([
                _cell(ht.get("test_type"), cell_style),
                _cell(ht.get("target_variable"), cell_style),
                _cell(ht.get("statistic"), cell_style),
                _cell(ht.get("p_value"), cell_style),
                _cell(verdict, cell_style),
                _cell(ht.get("conclusion"), cell_style),
            ])
        story.append(_styled_table(h_rows, [72, 108, 52, 48, 66, 202], slate_dark, center_cols=[2, 3, 4]))
    else:
        story.append(Paragraph("Insufficient mixed numeric/categorical groups for automatic hypothesis testing.", body_style))

    corr_cols = profile_dict.get("correlation_columns") or []
    pearson = profile_dict.get("pearson_matrix") or []
    if len(corr_cols) >= 2 and len(pearson) == len(corr_cols):
        pairs: List[tuple] = []
        for i in range(len(corr_cols)):
            for j in range(i + 1, len(corr_cols)):
                val = pearson[i][j]
                pairs.append((abs(float(val)), float(val), corr_cols[i], corr_cols[j]))
        pairs.sort(reverse=True)
        if pairs:
            story.append(Paragraph("Top Pearson Feature Correlations", h2_style))
            c_rows = [hdr_row(["Feature A", "Feature B", "Pearson r", "Strength"])]
            for abs_r, r_val, fa, fb in pairs[:8]:
                strength = "Strong" if abs_r >= 0.6 else ("Moderate" if abs_r >= 0.3 else "Weak")
                c_rows.append([
                    _cell(fa, cell_style),
                    _cell(fb, cell_style),
                    _cell(f"{r_val:.4f}", cell_style),
                    _cell(strength, cell_style),
                ])
            story.append(_styled_table(c_rows, [170, 170, 98, 110], slate_dark, center_cols=[2, 3]))

    # ==========================================================
    # SECTION 6: AUTONOMOUS MULTI-PARADIGM VISUAL ANALYTICS (ONE BY ONE)
    # ==========================================================
    viz_summary = full_results.get("visualizations_summary") or {}
    viz_data = full_results.get("visualizations_data") or {}
    if viz_summary or viz_data:
        _append_visualizations_story(story, viz_data, viz_summary, ctx)

    # ==========================================================
    # SECTION 7: AUTOML LEADERBOARD & HYPERPARAMETERS (ALL MODELS)
    # ==========================================================
    story.append(Paragraph("7. AutoML Model Tournament & Hyperparameters", h1_style))
    if automl_dict and automl_dict.get("leaderboard"):
        story.append(
            Paragraph(
                f"Problem Type: <b>{_safe(automl_dict.get('problem_type'))}</b> | "
                f"Target: <b>{_safe(automl_dict.get('target_column'))}</b> | "
                f"Champion Model: <b>{_safe(automl_dict.get('best_model'))}</b> ({len(automl_dict['leaderboard'])} models evaluated).",
                body_style,
            )
        )
        story.append(Spacer(1, 5))

        ml_rows = [hdr_row(["Rank", "Algorithm", "Primary Score", "Secondary Metrics", "Time", "Tuned Hyperparameters"])]
        for m in automl_dict["leaderboard"]:
            sec_metrics = ", ".join(f"{k}={v}" for k, v in (m.get("metrics") or {}).items()) or "—"
            hparams = ", ".join(f"{k}={v}" for k, v in (m.get("hyperparameters") or {}).items()) or "default"
            ml_rows.append([
                _cell(m.get("rank", 1), cell_style),
                _cell(m.get("model_name", ""), cell_style),
                _cell(f"{m.get('primary_metric_name', 'Score')}: {m.get('primary_metric_value', 0):.4f}", cell_style),
                _cell(sec_metrics, cell_style),
                _cell(f"{m.get('training_time_ms', 0):.1f}ms", cell_style),
                _cell(hparams, cell_style),
            ])
        story.append(_styled_table(ml_rows, [32, 122, 92, 130, 50, 122], primary_color, center_cols=[0, 4]))
    else:
        story.append(Paragraph("AutoML evaluation unavailable for the current dataset.", body_style))

    # ==========================================================
    # SECTION 8: EXPLAINABLE AI (SHAP, PERMUTATION & LIME)
    # ==========================================================
    xai_data = full_results.get("explainable_ai") or {}
    story.append(Paragraph("8. Explainable AI (TreeSHAP, Permutation Importance & LIME)", h1_style))
    shap_mean = (xai_data.get("shap") or {}).get("mean_abs_shap") or (automl_dict or {}).get("feature_importance") or []
    if shap_mean:
        story.append(Paragraph("Global Feature Importance (SHAP / Surrogate Ranking)", h2_style))
        f_rows = [hdr_row(["Rank", "Feature Attribute", "Importance / Mean |SHAP|"])]
        for idx, feat in enumerate(shap_mean[:10]):
            val = feat.get("mean_shap", feat.get("importance", 0))
            f_rows.append([
                _cell(f"#{idx + 1}", cell_style),
                _cell(feat.get("feature"), cell_style),
                _cell(f"{float(val):.4f}", cell_style),
            ])
        story.append(_styled_table(f_rows, [52, 260, 236], slate_dark, center_cols=[0, 2]))

    perm_list = xai_data.get("permutation_importance") or []
    if perm_list:
        story.append(Paragraph("Cross-Validated Permutation Importance", h2_style))
        p_rows = [hdr_row(["Feature Attribute", "Importance Mean", "Std Deviation"])]
        for item in perm_list[:8]:
            p_rows.append([
                _cell(item.get("feature"), cell_style),
                _cell(f"{item.get('importance_mean', 0):.4f}", cell_style),
                _cell(f"±{item.get('importance_std', 0):.4f}", cell_style),
            ])
        story.append(_styled_table(p_rows, [260, 144, 144], slate_dark, center_cols=[1, 2]))

    waterfall = (xai_data.get("shap") or {}).get("waterfall_sample") or {}
    waterfall_items = waterfall.get("features") or waterfall.get("contributions") or []
    if waterfall_items:
        pred_out = waterfall.get("prediction_value", waterfall.get("prediction"))
        story.append(
            Paragraph(
                f"Sample Waterfall Breakdown: Base Expected Value = <b>{_safe(waterfall.get('base_value'))}</b> -> "
                f"Predicted Output = <b>{_safe(pred_out)}</b>",
                h2_style,
            )
        )
        w_rows = [hdr_row(["Feature Driver", "SHAP Contribution", "Running Value"])]
        for step in waterfall_items:
            contrib = float(step.get("contribution", 0))
            sign = "+" if contrib >= 0 else ""
            w_rows.append([
                _cell(step.get("feature"), cell_style),
                _cell(f"{sign}{contrib:.4f}", cell_style),
                _cell(step.get("running_total", step.get("cumulative")), cell_style),
            ])
        story.append(_styled_table(w_rows, [240, 154, 154], primary_color, center_cols=[1, 2]))

    lime_list = xai_data.get("lime") or []
    if lime_list:
        story.append(Paragraph("LIME Local Surrogate Rules (Sample Instances)", h2_style))
        l_rows = [hdr_row(["Instance", "Actual / Predicted", "Local Decision Rule", "Weight", "Effect"])]
        for inst in lime_list[:2]:
            for feat in (inst.get("features") or [])[:4]:
                l_rows.append([
                    _cell(f"Row #{inst.get('instance_index', 0)}", cell_style),
                    _cell(f"{inst.get('actual_value')} / {inst.get('predicted_value')}", cell_style),
                    _cell(feat.get("rule"), cell_style),
                    _cell(feat.get("weight"), cell_style),
                    _cell(feat.get("direction"), cell_style),
                ])
        story.append(_styled_table(l_rows, [62, 106, 206, 74, 100], slate_dark, center_cols=[0, 3, 4]))

    # ==========================================================
    # SECTION 9: PYTORCH TABULAR DEEP LEARNING & STRATEGIC INSIGHTS
    # ==========================================================
    story.append(Paragraph("9. PyTorch Tabular Deep Learning & Strategic AI Business Insights", h1_style))
    dl_data = full_results.get("deep_learning") or {}
    if dl_data:
        _append_tabular_dl_story(story, dl_data, ctx)

    story.append(Paragraph("Strategic AI Business Insights & Actionable Recommendations", h2_style))

    resolved_insights = insights_list or []
    if resolved_insights:
        ins_rows = [hdr_row(["#", "Domain / Urgency", "Impact", "Recommendation & Action Plan"])]
        for idx, ins in enumerate(resolved_insights, start=1):
            title_clean = str(ins.get("title") or "").replace("`", "")
            desc_clean = str(ins.get("description") or "").replace("`", "")
            action_clean = str(ins.get("suggested_action") or "").replace("`", "")
            detail_html = (
                f"<b>{_safe(title_clean)}</b><br/>"
                f"{_safe(desc_clean)}<br/>"
                f"<i>Action: {_safe(action_clean)}</i>"
            )
            ins_rows.append([
                _cell(str(idx), cell_style),
                _cell(f"{ins.get('category', 'Strategy')} ({ins.get('urgency', 'Medium')})", cell_style),
                _cell(f"{ins.get('impact_score', 0)}", cell_style),
                Paragraph(detail_html, cell_style),
            ])
        story.append(_styled_table(ins_rows, [26, 118, 46, 358], primary_color, center_cols=[0, 2]))

    # ==========================================================
    # SECTION 10: MLOPS DRIFT MONITORING, STREAMING & DEPLOYMENT
    # ==========================================================
    story.append(Paragraph("10. MLOps Drift Monitoring, Stream Telemetry & REST Serving", h1_style))
    mlops = full_results.get("mlops") or {}
    drift = mlops.get("drift_report") or {}
    stream = mlops.get("stream_status") or {}
    deployments = mlops.get("deployments") or []

    if drift:
        story.append(
            Paragraph(
                f"Overall Drift Detected: <b>{'YES' if drift.get('overall_drift_detected') else 'NO'}</b> | "
                f"Data Drift Score: <b>{drift.get('data_drift_score', 0)}</b> | "
                f"Concept Drift Score: <b>{drift.get('concept_drift_score', 0)}</b> | "
                f"Performance Index: <b>{drift.get('performance_score', 0)}%</b>.",
                body_style,
            )
        )
        drift_details = drift.get("drift_details") or []
        if drift_details:
            story.append(Spacer(1, 4))
            d_rows = [hdr_row(["Monitored Feature", "PSI Score", "KS Test p-value", "Drift Status"])]
            for d in drift_details:
                d_rows.append([
                    _cell(d.get("feature_name"), cell_style),
                    _cell(d.get("psi_score"), cell_style),
                    _cell(d.get("ks_pvalue"), cell_style),
                    _cell(d.get("drift_status"), cell_style),
                ])
            story.append(_styled_table(d_rows, [200, 108, 110, 130], slate_dark, center_cols=[1, 2, 3]))

    if stream:
        story.append(
            Paragraph(
                f"Streaming Engine (Simulated Telemetry): <b>{_safe(stream.get('engine'))}</b> | "
                f"Status: <b>{_safe(stream.get('status'))}</b> | "
                f"Throughput: <b>{stream.get('records_per_second', 0):,} rec/sec</b> | "
                f"Latency: <b>{stream.get('latency_ms', 0)} ms</b>.",
                body_style,
            )
        )

    active_dep = deployments[0] if deployments else {}
    endpoint_url = active_dep.get("endpoint_url", "/api/mlops/predict/dep-prod-1")
    dep_model = active_dep.get("model_name", (automl_dict or {}).get("best_model", "Champion Model"))
    sample_row = first_5[0] if first_5 else {}
    target_name = (automl_dict or {}).get("target_column") or profile_dict.get("suggested_target")
    sample_features = {
        k: v
        for k, v in sample_row.items()
        if k not in ("_row_num", target_name)
    }
    sample_features = dict(list(sample_features.items())[:3])
    import json as _json
    sample_payload = _json.dumps({"features": sample_features}, default=str)
    story.append(
        KeepTogether([
            Paragraph(
                f"Active Deployment: <b>{_safe(dep_model)}</b> (Stage: <b>{_safe(active_dep.get('stage', 'Production'))}</b>, "
                f"Version: <b>{_safe(active_dep.get('version', 'v1.2.0-rc1'))}</b>, "
                f"Calls Recorded: <b>{active_dep.get('total_calls', 0):,}</b>)",
                h2_style,
            ),
            Paragraph(
                f'curl -X POST "http://localhost:8000{_safe(endpoint_url)}" -H "Content-Type: application/json" -d \'{_safe(sample_payload)}\'',
                mono_style,
            ),
        ])
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("Report finalized by DataPilot AI Autonomous Intelligence Engine.", subtitle_style))

    doc.build(story)
    buffer.seek(0)
    return buffer.getvalue()
