import io
import os
import tempfile
import textwrap
from typing import Any, Dict, List, Optional

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "datapilot_mpl"))

import matplotlib

matplotlib.use("Agg")
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np


PALETTE = ["#0891b2", "#6366f1", "#10b981", "#f59e0b", "#ec4899", "#8b5cf6", "#14b8a6", "#f97316"]


def _fig_to_png_bytes(fig: Figure) -> bytes:
    buf = io.BytesIO()
    FigureCanvasAgg(fig)
    fig.savefig(buf, format="png", dpi=80, bbox_inches="tight", facecolor="#ffffff")
    fig.clear()
    buf.seek(0)
    return buf.getvalue()


def _style_ax(ax: Any, title: str) -> None:
    ax.set_facecolor("#f8fafc")
    ax.grid(True, linestyle="--", linewidth=0.5, color="#cbd5e1", alpha=0.8)
    ax.tick_params(colors="#334155", labelsize=7)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#94a3b8")
        ax.spines[spine].set_linewidth(0.7)
    ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)


def _trim_label(val: Any, max_len: int = 20) -> str:
    s = str(val)
    if len(s) <= max_len:
        return s
    return textwrap.fill(s, width=max(16, max_len), break_long_words=False)


def render_viz_chart_png(chart_id: str, chart_obj: Dict[str, Any]) -> Optional[bytes]:
    """
    Renders any viz_engine chart dictionary into a crisp full-color PNG image
    using headless Matplotlib ('Agg') for embedding inside Section 6 of the PDF report.
    """
    if not isinstance(chart_obj, dict):
        return None

    title = textwrap.fill(str(chart_obj.get("title", chart_id)), width=50, break_long_words=False)
    fig = Figure(figsize=(4.4, 2.55))
    ax = fig.add_subplot(111)

    try:
        # 1. Five-number summary Box Plot
        if "stats" in chart_obj and isinstance(chart_obj["stats"], dict):
            st = chart_obj["stats"]
            q1 = float(st.get("q1", 0))
            med = float(st.get("median", 0))
            q3 = float(st.get("q3", 0))
            vmin = float(st.get("min", q1))
            vmax = float(st.get("max", q3))
            _style_ax(ax, title)
            ax.plot([vmin, vmax], [0.5, 0.5], color="#475569", linewidth=2.2, zorder=1)
            ax.plot([vmin, vmin], [0.35, 0.65], color="#0f172a", linewidth=2.0)
            ax.plot([vmax, vmax], [0.35, 0.65], color="#0f172a", linewidth=2.0)
            ax.barh([0.5], [max(1e-6, q3 - q1)], left=[q1], height=0.38, color="#0891b2", alpha=0.85, edgecolor="#0e7490", zorder=2)
            ax.plot([med, med], [0.30, 0.70], color="#f59e0b", linewidth=2.6, zorder=3)
            ax.set_yticks([])
            for val, lbl, y_off in [
                (vmin, f"Min\n{vmin:.2f}", 0.14),
                (q1, f"Q1\n{q1:.2f}", 0.82),
                (med, f"Med\n{med:.2f}", 0.12),
                (q3, f"Q3\n{q3:.2f}", 0.82),
                (vmax, f"Max\n{vmax:.2f}", 0.14),
            ]:
                ax.text(val, y_off, lbl, ha="center", va="center", fontsize=6.5, color="#0f172a", fontweight="bold")
            span = max(1e-3, vmax - vmin)
            ax.set_xlim(vmin - span * 0.12, vmax + span * 0.12)
            ax.set_ylim(0.0, 1.0)
            return _fig_to_png_bytes(fig)

        # 2. Correlation Matrix Heatmap
        if "matrix" in chart_obj and "columns" in chart_obj:
            cols = [str(c) for c in chart_obj.get("columns") or []]
            mat = np.array(chart_obj.get("matrix") or [], dtype=float)
            if mat.size == 0:
                fig.clear()
                return None
            im = ax.imshow(mat, cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
            ax.set_xticks(range(len(cols)))
            ax.set_yticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=30, ha="right", fontsize=6.5, color="#0f172a")
            ax.set_yticklabels(cols, fontsize=6.5, color="#0f172a")
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    v = mat[i, j]
                    ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6.5, color="#ffffff" if abs(v) > 0.55 else "#0f172a", fontweight="bold")
            ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03).ax.tick_params(labelsize=6)
            return _fig_to_png_bytes(fig)

        # 3. Feature Cluster Heatmap (`records: [{'id': 'Rec-1', 'values': [...]}]`)
        if "records" in chart_obj and "features" in chart_obj:
            feats = [str(f) for f in chart_obj.get("features") or []]
            recs = chart_obj.get("records") or []
            rows_mat: List[List[float]] = []
            for r in recs:
                if isinstance(r, dict) and isinstance(r.get("values"), list):
                    rows_mat.append([float(x) for x in r["values"]])
                elif isinstance(r, dict):
                    rows_mat.append([float(r.get(f_orig, 0.0)) for f_orig in (chart_obj.get("features") or [])])
            mat = np.array(rows_mat, dtype=float)
            if mat.size == 0:
                fig.clear()
                return None
            vmax = max(1.0, float(np.max(np.abs(mat))))
            im = ax.imshow(mat, cmap="viridis", vmin=-vmax, vmax=vmax, aspect="auto")
            ax.set_xticks(range(len(feats)))
            ax.set_xticklabels(feats, rotation=25, ha="right", fontsize=6.5, color="#0f172a")
            ax.set_ylabel("Sample Index", fontsize=7, color="#334155")
            ax.tick_params(axis="y", labelsize=6.5, colors="#334155")
            ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
            fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03).ax.tick_params(labelsize=6)
            return _fig_to_png_bytes(fig)

        # 4. Funnel Stages (`stages: [{'stage': ..., 'count': 150, ...}]`)
        if "stages" in chart_obj and isinstance(chart_obj["stages"], list):
            stages = chart_obj["stages"][:6]
            labels = [_trim_label(s.get("stage", s.get("name", f"S{i+1}")), 16) for i, s in enumerate(stages)][::-1]
            vals = [float(s.get("count", s.get("value", 0))) for s in stages][::-1]
            _style_ax(ax, title)
            max_v = max(1.0, max(vals))
            lefts = [(max_v - v) * 0.5 for v in vals]
            bars = ax.barh(labels, vals, left=lefts, color=PALETTE[: len(vals)], height=0.62, edgecolor="#ffffff")
            for bar, v in zip(bars, vals):
                ax.text(max_v * 0.5, bar.get_y() + bar.get_height() / 2.0, f"{v:,.0f}", ha="center", va="center", fontsize=7, fontweight="bold", color="#ffffff")
            ax.set_xlim(0, max_v * 1.05)
            ax.set_xticks([])
            return _fig_to_png_bytes(fig)

        # 5. Sankey Resource Flows
        if "links" in chart_obj and isinstance(chart_obj["links"], list):
            links = chart_obj["links"][:6]
            labels = [f"{_trim_label(l.get('source', ''), 8)}→{_trim_label(l.get('target', ''), 8)}" for l in links][::-1]
            vals = [float(l.get("value", 0)) for l in links][::-1]
            _style_ax(ax, title)
            bars = ax.barh(labels, vals, color=PALETTE[: len(vals)], height=0.58)
            for bar, v in zip(bars, vals):
                ax.text(v, bar.get_y() + bar.get_height() / 2.0, f" {v:,.0f}", va="center", ha="left", fontsize=6.8, color="#0f172a")
            ax.set_xlim(0, max(1.0, max(vals) * 1.18))
            return _fig_to_png_bytes(fig)

        # 6. Variance Bridge Waterfall (`steps: [{'step': ..., 'delta': ..., 'type': 'base'|'positive'|'negative'|'total'}]`)
        if "steps" in chart_obj and isinstance(chart_obj["steps"], list):
            steps = chart_obj["steps"]
            names = [_trim_label(s.get("step", s.get("name", f"S{i+1}")), 12) for i, s in enumerate(steps)]
            raw_vals = [float(s.get("delta", s.get("value", 0))) for s in steps]
            types = [str(s.get("type", "")) for s in steps]
            _style_ax(ax, title)
            running = 0.0
            tops: List[float] = []
            for idx, (nm, v, stype) in enumerate(zip(names, raw_vals, types)):
                is_first = idx == 0 or stype == "base"
                is_last = idx == len(steps) - 1 or stype == "total"
                if is_first:
                    bottom, height, clr = 0.0, abs(v), "#475569"
                    running = v
                elif is_last:
                    bottom, height, clr = 0.0, abs(v), "#0891b2"
                else:
                    bottom = running if v >= 0 else running + v
                    height = abs(v)
                    clr = "#10b981" if v >= 0 else "#ec4899"
                    running += v
                tops.append(bottom + height)
                ax.bar(idx, max(1e-3, height), bottom=min(bottom, bottom + height), color=clr, width=0.58, edgecolor="#ffffff")
                ax.text(
                    idx,
                    bottom + height,
                    f"{v:+,.0f}" if not (is_first or is_last) else f"{v:,.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=6.4,
                    color="#0f172a",
                    fontweight="bold",
                )
            ax.set_xticks(range(len(names)))
            ax.set_xticklabels(names, rotation=20, ha="right", fontsize=6.2)
            ax.set_ylim(0, max(1.0, max(tops) * 1.18))
            return _fig_to_png_bytes(fig)

        # 7. KPI Scorecards (`kpis` list or dict) & Revenue & Location Intelligence Dict Cards
        card_pairs: List[tuple] = []
        if "kpis" in chart_obj and isinstance(chart_obj["kpis"], list):
            for kpi in chart_obj["kpis"][:4]:
                if isinstance(kpi, dict):
                    sub = f" ({kpi['trend']})" if kpi.get("trend") else ""
                    card_pairs.append((kpi.get("metric", "KPI"), f"{kpi.get('value', '—')}{sub}"))
        elif "kpis" in chart_obj and isinstance(chart_obj["kpis"], dict):
            card_pairs = [(k, v) for k, v in chart_obj["kpis"].items()]
        elif "total_volume" in chart_obj:
            card_pairs = [
                ("Total Volume", chart_obj.get("total_volume")),
                ("Mean Transaction", chart_obj.get("mean_transaction")),
                ("Top Decile Yield", chart_obj.get("top_decile_yield")),
            ]
        elif "top_market" in chart_obj:
            card_pairs = [
                ("Top Market", chart_obj.get("top_market")),
                ("Highest Growth", chart_obj.get("highest_growth_territory")),
                ("Coverage Index", chart_obj.get("coverage_index")),
            ]
        if card_pairs:
            ax.axis("off")
            ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
            n = len(card_pairs)
            for idx, (k, v) in enumerate(card_pairs[:4]):
                x0 = (idx % 2) * 0.5 + 0.02
                y0 = 0.53 if idx < 2 and n > 2 else (0.06 if n > 2 else 0.22)
                h_box = 0.39 if n > 2 else 0.58
                rect = Rectangle((x0, y0), 0.46, h_box, facecolor="#f8fafc", edgecolor=PALETTE[idx % len(PALETTE)], linewidth=1.6)
                ax.add_patch(rect)
                ax.text(x0 + 0.23, y0 + h_box * 0.72, str(k).replace("_", " ").upper()[:24], ha="center", va="center", fontsize=6.2, color="#475569", fontweight="bold")
                if isinstance(v, float):
                    val_txt = f"{v:,.2f}"
                elif isinstance(v, int):
                    val_txt = f"{v:,}"
                else:
                    val_txt = textwrap.fill(str(v), width=20)
                fsize = 7.0 if "\n" in val_txt or len(val_txt) > 16 else 8.4
                ax.text(x0 + 0.23, y0 + h_box * 0.32, val_txt, ha="center", va="center", fontsize=fsize, color=PALETTE[idx % len(PALETTE)], fontweight="bold")
            return _fig_to_png_bytes(fig)

        # 8. Customer Segmentation (`segments: [{'tier': ..., 'share': '28%', ...}]`)
        if "segments" in chart_obj and isinstance(chart_obj["segments"], list):
            segs = chart_obj["segments"][:5]
            labels = [_trim_label(s.get("tier", s.get("segment", f"Seg{i+1}")), 18) for i, s in enumerate(segs)][::-1]
            vals: List[float] = []
            for s in segs[::-1]:
                raw_sh = s.get("share", s.get("share_pct", s.get("avg_score", 0)))
                try:
                    vals.append(float(str(raw_sh).rstrip("%").strip()))
                except Exception:
                    vals.append(0.0)
            _style_ax(ax, title)
            bars = ax.barh(labels, vals, color=PALETTE[: len(vals)], height=0.56)
            for bar, v in zip(bars, vals):
                ax.text(v, bar.get_y() + bar.get_height() / 2.0, f" {v:.0f}%", va="center", fontsize=7, color="#0f172a", fontweight="bold")
            ax.set_xlim(0, max(10.0, max(vals) * 1.22))
            return _fig_to_png_bytes(fig)

        # 9. Forward 10-Step Forecast Graph (`forecast: [{'horizon': '+1t', 'predicted': ..., 'ci_lower': ..., 'ci_upper': ...}]`)
        if "forecast" in chart_obj and isinstance(chart_obj["forecast"], list):
            pts = chart_obj["forecast"]
            steps = [p.get("horizon", p.get("step", f"+{i+1}t")) for i, p in enumerate(pts)]
            f_vals = [float(p.get("predicted", p.get("forecast", 0))) for p in pts]
            lo_vals = [float(p.get("ci_lower", p.get("lower", f))) for p, f in zip(pts, f_vals)]
            hi_vals = [float(p.get("ci_upper", p.get("upper", f))) for p, f in zip(pts, f_vals)]
            x = np.arange(len(steps))
            _style_ax(ax, title)
            ax.fill_between(x, lo_vals, hi_vals, color="#0891b2", alpha=0.18, label="95% CI")
            ax.plot(x, f_vals, color="#0891b2", linewidth=2.2, marker="o", markersize=4, label="Forecast")
            ax.plot(x, lo_vals, color="#6366f1", linestyle="--", linewidth=0.9)
            ax.plot(x, hi_vals, color="#6366f1", linestyle="--", linewidth=0.9)
            ax.set_xticks(x)
            ax.set_xticklabels(steps, rotation=25, fontsize=6.5)
            ax.legend(fontsize=6.5, loc="best")
            return _fig_to_png_bytes(fig)

        # 10. Geospatial Points / Choropleth Regions (`regions: [{'country': ..., 'value': 8420, ...}]`)
        if "points" in chart_obj and isinstance(chart_obj["points"], list):
            pts = chart_obj["points"]
            lons = [float(p.get("lon", 0)) for p in pts]
            lats = [float(p.get("lat", 0)) for p in pts]
            sizes = [max(18.0, float(p.get("intensity", 10)) * 2.2) for p in pts]
            _style_ax(ax, title)
            sc = ax.scatter(lons, lats, s=sizes, c=sizes, cmap="plasma", alpha=0.78, edgecolors="#0f172a", linewidths=0.4)
            ax.set_xlabel("Longitude", fontsize=7, color="#334155")
            ax.set_ylabel("Latitude", fontsize=7, color="#334155")
            fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.03).ax.tick_params(labelsize=6)
            return _fig_to_png_bytes(fig)

        if "regions" in chart_obj and isinstance(chart_obj["regions"], list):
            regs = chart_obj["regions"][:6]
            labels = [_trim_label(r.get("country", r.get("region", f"R{i+1}")), 14) for i, r in enumerate(regs)][::-1]
            vals = [float(r.get("value", r.get("density_index", r.get("count", 0)))) for r in regs][::-1]
            _style_ax(ax, title)
            bars = ax.barh(labels, vals, color=PALETTE[: len(vals)], height=0.56)
            for bar, v in zip(bars, vals):
                ax.text(v, bar.get_y() + bar.get_height() / 2.0, f" {v:,.0f}", va="center", fontsize=6.8, color="#0f172a")
            ax.set_xlim(0, max(1.0, max(vals) * 1.20))
            return _fig_to_png_bytes(fig)

        # 11. Generic List Payloads (`data`)
        data = chart_obj.get("data")
        if not isinstance(data, list) or not data:
            fig.clear()
            return None

        # 11a. Radar Polar Chart
        if chart_id == "radar_chart":
            fig.clear()
            fig = Figure(figsize=(4.4, 2.65))
            ax_pol = fig.add_subplot(111, polar=True)
            cats = [_trim_label(d.get("metric", ""), 12) for d in data]
            vals = [float(d.get("score", 0)) for d in data]
            angles = np.linspace(0, 2 * np.pi, len(cats), endpoint=False).tolist()
            vals_c = vals + [vals[0]]
            angles_c = angles + [angles[0]]
            ax_pol.plot(angles_c, vals_c, color="#0891b2", linewidth=2.0)
            ax_pol.fill(angles_c, vals_c, color="#0891b2", alpha=0.25)
            ax_pol.set_thetagrids(np.degrees(angles), cats, fontsize=7, color="#0f172a")
            ax_pol.set_ylim(0, 105)
            ax_pol.tick_params(axis="y", labelsize=6, colors="#475569")
            ax_pol.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=10)
            return _fig_to_png_bytes(fig)

        # 11b. Pie / Donut Charts
        if chart_id in {"pie_chart", "continent_share"}:
            labels = [_trim_label(d.get("name", ""), 14) for d in data[:7]]
            vals = [max(0.0, float(d.get("value", 0))) for d in data[:7]]
            ax.pie(
                vals,
                labels=labels,
                autopct="%1.1f%%",
                colors=PALETTE[: len(vals)],
                pctdistance=0.76,
                wedgeprops={"width": 0.48, "edgecolor": "#ffffff"},
                textprops={"fontsize": 6.8, "color": "#0f172a"},
            )
            ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
            return _fig_to_png_bytes(fig)

        # 11c. Pareto 80/20 Dual-Axis Chart
        if chart_id == "pareto_chart":
            labels = [_trim_label(d.get("category", ""), 12) for d in data[:8]]
            vals = [float(d.get("value", 0)) for d in data[:8]]
            cums = [float(d.get("cumulative_pct", 0)) for d in data[:8]]
            x = np.arange(len(labels))
            _style_ax(ax, title)
            ax.bar(x, vals, color=PALETTE[0], width=0.55, alpha=0.88)
            ax.set_xticks(x)
            ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=6.5)
            ax2 = ax.twinx()
            ax2.plot(x, cums, color="#f59e0b", marker="o", markersize=4, linewidth=2.0)
            ax2.set_ylim(0, 108)
            ax2.tick_params(axis="y", labelsize=6.5, colors="#b45309")
            return _fig_to_png_bytes(fig)

        # 11d. Scatter / Bubble / Pairwise / Swarm / Strip / Q-Q Calibration
        if chart_id in {"scatter_plot", "bubble_chart", "pair_plot", "swarm_plot", "strip_plot", "strip_chart", "qq_plot"}:
            _style_ax(ax, title)
            if chart_id == "qq_plot":
                xs = [float(d.get("theoretical", 0)) for d in data]
                ys = [float(d.get("observed", 0)) for d in data]
                lo, hi = min(xs + ys), max(xs + ys)
                ax.plot([lo, hi], [lo, hi], color="#ec4899", linestyle="--", linewidth=1.3, label="Normal Ref (y=x)")
                ax.scatter(xs, ys, color="#0891b2", s=26, alpha=0.88, edgecolors="#ffffff", linewidths=0.4)
                ax.set_xlabel("Theoretical Z", fontsize=6.8)
                ax.set_ylabel("Observed Z", fontsize=6.8)
                ax.legend(fontsize=6.3, loc="best")
            elif chart_id in {"scatter_plot", "bubble_chart"}:
                xs = [float(d.get("x", 0)) for d in data]
                ys = [float(d.get("y", 0)) for d in data]
                sz = [max(16.0, float(d.get("z", d.get("size", 12))) * 3.6) if ("z" in d or "size" in d) else 36.0 for d in data]
                sc = ax.scatter(xs, ys, s=sz, c=sz if "size" in data[0] else np.arange(len(xs)), cmap="viridis", alpha=0.78, edgecolors="#ffffff", linewidths=0.5)
                fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.03).ax.tick_params(labelsize=6)
            elif chart_id == "pair_plot":
                dims = chart_obj.get("dimensions") or []
                if len(dims) >= 2:
                    xs = [float(d.get(dims[0], 0)) for d in data]
                    ys = [float(d.get(dims[1], 0)) for d in data]
                    cs = [float(d.get(dims[2], 1)) if len(dims) > 2 else i for i, d in enumerate(data)]
                    sc = ax.scatter(xs, ys, c=cs, cmap="plasma", s=34, alpha=0.85, edgecolors="#ffffff", linewidths=0.4)
                    ax.set_xlabel(dims[0], fontsize=7)
                    ax.set_ylabel(dims[1], fontsize=7)
                    fig.colorbar(sc, ax=ax, fraction=0.04, pad=0.03).ax.tick_params(labelsize=6)
            elif chart_id == "swarm_plot":
                xs = [float(d.get("index", i)) for i, d in enumerate(data)]
                ys = [float(d.get("val", 0)) for d in data]
                ax.scatter(xs, ys, c=ys, cmap="coolwarm", s=26, alpha=0.85, edgecolors="#0f172a", linewidths=0.3)
            else:
                groups = list(dict.fromkeys(str(d.get("category", d.get("group", "Group"))) for d in data))
                g_map = {g: idx for idx, g in enumerate(groups)}
                for d in data:
                    grp = str(d.get("category", d.get("group", "Group")))
                    gi = g_map.get(grp, 0)
                    ax.scatter([float(d.get("value", 0))], [gi], color=PALETTE[gi % len(PALETTE)], s=28, alpha=0.72)
                ax.set_yticks(range(len(groups)))
                ax.set_yticklabels([_trim_label(g, 13) for g in groups], fontsize=6.5)
                ax.set_ylim(-0.5, max(0.5, len(groups) - 0.5))
            return _fig_to_png_bytes(fig)

        # 11e. Histograms, Bars, Treemap Mosaic, Concentric Sunburst, Violin, Lag, Grouped & Dot Plots
        if chart_id in {
            "histogram", "bar_chart", "treemap", "sunburst_chart", "violin_plot", "lag_analysis",
            "feature_mean_dotplot", "variance_decomposition", "cohort_retention", "decile_lift",
            "category_efficiency", "diff_momentum", "distribution_shift", "territory_growth",
            "hub_latency", "market_penetration", "corridor_throughput",
        }:
            _style_ax(ax, title)
            if chart_id == "histogram":
                labels = [_trim_label(d.get("bin", d.get("range", "")), 10) for d in data]
                vals = [float(d.get("count", 0)) for d in data]
                ax.bar(range(len(labels)), vals, color=[PALETTE[i % 2] for i in range(len(labels))], width=0.76)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=5.8)
            elif chart_id == "treemap":
                ax.axis("off")
                ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
                items = [(d.get("name", ""), float(d.get("size", 1.0)), d.get("count")) for d in data[:6]]
                total_sz = max(1e-6, sum(it[1] for it in items))
                x_cur = 0.02
                for idx, (nm, sz, cnt) in enumerate(items):
                    w = (sz / total_sz) * 0.96
                    rect_w = max(0.08, w - 0.012)
                    rect = Rectangle((x_cur, 0.08), rect_w, 0.84, facecolor=PALETTE[idx % len(PALETTE)], edgecolor="#ffffff", linewidth=1.8, alpha=0.9)
                    ax.add_patch(rect)
                    lbl = _trim_label(nm, 9 if rect_w < 0.22 else 12)
                    sub = f"{sz:,.1f}" + (f"\n(n={cnt})" if cnt is not None else "")
                    ax.text(x_cur + rect_w * 0.5, 0.50, f"{lbl}\n{sub}", ha="center", va="center", fontsize=5.4 if rect_w < 0.22 else 6.3, color="#ffffff", fontweight="bold")
                    x_cur += w
            elif chart_id == "sunburst_chart":
                ax.axis("off")
                parents: Dict[str, float] = {}
                child_vals: List[float] = []
                child_clrs: List[str] = []
                for idx, d in enumerate(data[:8]):
                    p = str(d.get("parent", "Other"))
                    v = max(1.0, float(d.get("value", 1.0)))
                    parents[p] = parents.get(p, 0.0) + v
                    child_vals.append(v)
                    child_clrs.append(PALETTE[idx % len(PALETTE)])
                p_labels = [_trim_label(k, 10) for k in parents.keys()]
                p_vals = list(parents.values())
                ax.pie(child_vals, radius=0.95, colors=child_clrs, wedgeprops={"width": 0.30, "edgecolor": "#ffffff"})
                ax.pie(p_vals, radius=0.63, labels=p_labels, labeldistance=0.45, colors=PALETTE[: len(p_vals)], wedgeprops={"width": 0.36, "edgecolor": "#ffffff"}, textprops={"fontsize": 5.8, "color": "#ffffff", "fontweight": "bold"})
                c_legend = [f"{_trim_label(d.get('parent',''),8)}>{_trim_label(d.get('child',''),6)}: {d.get('value',0)}" for d in data[:6]]
                ax.legend(c_legend, loc="center left", bbox_to_anchor=(0.94, 0.5), fontsize=5.6, frameon=False)
                ax.set_title(title, fontsize=8.5, fontweight="bold", color="#0f172a", pad=6)
            elif chart_id in {"distribution_shift", "market_penetration"}:
                labels = [_trim_label(d.get("category", ""), 10) for d in data]
                k1, k2 = ("first_half", "second_half") if chart_id == "distribution_shift" else ("actual", "target")
                l1, l2 = ("First Half", "Second Half") if chart_id == "distribution_shift" else ("Actual", "Target")
                v1 = [float(d.get(k1, 0)) for d in data]
                v2 = [float(d.get(k2, 0)) for d in data]
                x = np.arange(len(labels))
                ax.bar(x - 0.18, v1, width=0.35, color=PALETTE[0], label=l1)
                ax.bar(x + 0.18, v2, width=0.35, color=PALETTE[1], label=l2)
                ax.set_xticks(x)
                ax.set_xticklabels(labels, fontsize=6.5)
                ax.legend(fontsize=6.3, loc="best")
            elif chart_id == "feature_mean_dotplot":
                labels = [_trim_label(d.get("category", ""), 14) for d in data][::-1]
                vals = [float(d.get("value", 0)) for d in data][::-1]
                errs = [float(d.get("std", 0)) for d in data][::-1]
                y = np.arange(len(labels))
                ax.errorbar(vals, y, xerr=errs, fmt="o", color="#0891b2", ecolor="#6366f1", elinewidth=1.6, capsize=3, markersize=5)
                ax.set_yticks(y)
                ax.set_yticklabels(labels, fontsize=6.5)
            elif chart_id == "violin_plot":
                labels = [_trim_label(d.get("category", d.get("group", "")), 13) for d in data[:6]]
                meds = [float(d.get("median", 0)) for d in data[:6]]
                q25s = [float(d.get("q25", m)) for d, m in zip(data[:6], meds)]
                q75s = [float(d.get("q75", m)) for d, m in zip(data[:6], meds)]
                mins = [float(d.get("min", q2)) for d, q2 in zip(data[:6], q25s)]
                maxs = [float(d.get("max", q7)) for d, q7 in zip(data[:6], q75s)]
                y_pos = np.arange(len(labels))
                for i in range(len(labels)):
                    clr = PALETTE[i % len(PALETTE)]
                    ax.plot([mins[i], maxs[i]], [i, i], color="#64748b", linewidth=2.0)
                    ax.barh([i], [max(1e-3, q75s[i] - q25s[i])], left=[q25s[i]], height=0.38, color=clr, alpha=0.82)
                    ax.scatter([meds[i]], [i], color="#f59e0b", edgecolors="#0f172a", s=40, zorder=4)
                ax.set_yticks(y_pos)
                ax.set_yticklabels(labels, fontsize=6.5)
            elif chart_id in {"lag_analysis", "diff_momentum"}:
                key_x = "lag" if chart_id == "lag_analysis" else "step"
                key_y = "autocorr" if chart_id == "lag_analysis" else "value"
                labels = [str(d.get(key_x, "")) for d in data]
                vals = [float(d.get(key_y, 0)) for d in data]
                clrs = ["#10b981" if v >= 0 else "#ec4899" for v in vals]
                ax.bar(range(len(labels)), vals, color=clrs, width=0.65)
                ax.axhline(0.0, color="#64748b", linewidth=0.8)
                if len(labels) <= 10:
                    ax.set_xticks(range(len(labels)))
                    ax.set_xticklabels(labels, fontsize=6.3)
            else:
                labels = [_trim_label(d.get("category", d.get("name", "")), 14) for d in data[:10]]
                vals = [float(d.get("count", d.get("value", 0))) for d in data[:10]]
                ax.bar(range(len(labels)), vals, color=[PALETTE[i % len(PALETTE)] for i in range(len(labels))], width=0.58)
                ax.set_xticks(range(len(labels)))
                ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=6.2)
            return _fig_to_png_bytes(fig)

        # 11f. Continuous Curves
        _style_ax(ax, title)
        if chart_id == "moving_average":
            xs = np.arange(len(data))
            ax.plot(xs, [float(d.get("actual", 0)) for d in data], color="#94a3b8", linewidth=1.1, label="Actual")
            ax.plot(xs, [float(d.get("ma_7", d.get("ma_short", 0))) for d in data], color="#0891b2", linewidth=2.0, label="Short MA")
            ax.plot(xs, [float(d.get("ma_14", d.get("ma_long", 0))) for d in data], color="#f59e0b", linewidth=1.8, label="Long MA")
            ax.legend(fontsize=6.5, loc="best")
        elif chart_id == "ewma_control":
            xs = np.arange(len(data))
            ucl = [float(d.get("ucl", 0)) for d in data]
            lcl = [float(d.get("lcl", 0)) for d in data]
            ax.fill_between(xs, lcl, ucl, color="#0891b2", alpha=0.14, label="±1.5σ Control")
            ax.plot(xs, [float(d.get("actual", 0)) for d in data], color="#94a3b8", linewidth=1.0, label="Actual")
            ax.plot(xs, [float(d.get("ewma", 0)) for d in data], color="#0891b2", linewidth=2.1, label="EWMA")
            ax.legend(fontsize=6.2, loc="best")
        elif chart_id == "trend_analysis":
            xs = np.arange(len(data))
            ax.plot(xs, [float(d.get("raw", 0)) for d in data], color="#94a3b8", linewidth=1.1, label="Raw")
            ax.plot(xs, [float(d.get("trend", 0)) for d in data], color="#0891b2", linewidth=2.3, label="Trend")
            ax.legend(fontsize=6.5, loc="best")
        elif chart_id == "area_chart":
            xs = np.arange(len(data))
            y1 = [float(d.get("primary", 0)) for d in data]
            y2 = [float(d.get("secondary", 0)) for d in data]
            ax.fill_between(xs, y1, color="#0891b2", alpha=0.30)
            ax.plot(xs, y1, color="#0891b2", linewidth=1.8, label="Primary")
            ax.fill_between(xs, y2, color="#6366f1", alpha=0.25)
            ax.plot(xs, y2, color="#6366f1", linewidth=1.6, label="Secondary")
            ax.legend(fontsize=6.5, loc="best")
        elif chart_id == "rolling_statistics":
            xs = np.arange(len(data))
            rm = [float(d.get("rolling_mean", 0)) for d in data]
            rs = [float(d.get("rolling_std") or 0) for d in data]
            ax.fill_between(xs, [m - s for m, s in zip(rm, rs)], [m + s for m, s in zip(rm, rs)], color="#10b981", alpha=0.22, label="±1σ Band")
            ax.plot(xs, rm, color="#10b981", linewidth=2.0, label="Rolling Mean")
            ax.legend(fontsize=6.5, loc="best")
        else:
            x_key = next((k for k in ("midpoint", "index", "step", "point", "x", "period", "value") if k in data[0]), None)
            y_key = next((k for k in ("count", "density", "kde", "percentile", "seasonal_component", "value") if k in data[0] and k != x_key), None)
            if y_key is None:
                fig.clear()
                return None
            ys = [float(d.get(y_key, 0)) for d in data]
            if x_key and isinstance(data[0].get(x_key), (int, float)):
                xs = [float(d.get(x_key, i)) for i, d in enumerate(data)]
            else:
                xs = np.arange(len(ys))
                if x_key:
                    step_t = max(1, len(data) // 6)
                    ax.set_xticks(xs[::step_t])
                    ax.set_xticklabels([_trim_label(data[k][x_key], 8) for k in range(0, len(data), step_t)], fontsize=6.5)
            clr = "#6366f1" if chart_id in {"density_plot", "kde_plot"} else ("#8b5cf6" if chart_id in {"seasonality_analysis", "frequency_polygon"} else "#0891b2")
            ax.fill_between(xs, ys, color=clr, alpha=0.22)
            ax.plot(xs, ys, color=clr, linewidth=2.1, marker="o" if chart_id == "frequency_polygon" else None, markersize=3.5)
        return _fig_to_png_bytes(fig)
    except Exception:
        fig.clear()
        return None


def render_dl_loss_curve_png(dl_dict: Dict[str, Any]) -> Optional[bytes]:
    """Renders multi-architecture PyTorch training/validation loss curves for the PDF report."""
    curves = dl_dict.get("loss_curves") or []
    if not curves:
        return None
    fig = Figure(figsize=(5.4, 2.35))
    ax = fig.add_subplot(111)
    try:
        epochs = [int(pt.get("epoch", idx + 1)) for idx, pt in enumerate(curves)]
        ax.plot(epochs, [float(pt.get("resnet_val_loss", 0.0)) for pt in curves], color="#0891b2", linewidth=2.0, label="TabularResNet Val")
        ax.plot(epochs, [float(pt.get("mlp_val_loss", 0.0)) for pt in curves], color="#6366f1", linewidth=2.0, label="TabularMLP Val")
        ax.plot(epochs, [float(pt.get("ae_val_loss", 0.0)) for pt in curves], color="#10b981", linewidth=1.8, linestyle="--", label="Autoencoder Val MSE")
        _style_ax(ax, "PyTorch Tabular Deep Learning Validation Loss Curves")
        ax.set_xlabel("Epoch", fontsize=7, color="#334155")
        ax.set_ylabel("Loss", fontsize=7, color="#334155")
        ax.legend(fontsize=6.5, loc="best")
        return _fig_to_png_bytes(fig)
    except Exception:
        fig.clear()
        return None
