import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  Radar,
  RadarChart,
  PolarAngleAxis,
  PolarGrid,
  PolarRadiusAxis,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "@/lib/recharts";
import {
  BarChart3,
  Compass,
  Globe,
  Layers,
  LineChart as LineChartIcon,
  TrendingUp,
} from "@/lib/lucide-react";
import { Badge } from "@/components/ui/badge";
import { apiGet } from "@/lib/api";
import { getChartTheme } from "@/lib/chart-theme";
import { useTheme } from "@/lib/theme-context";
import type { DatasetProfile } from "@/types/analytics";

interface VisualizationsSectionProps {
  profile: DatasetProfile;
}

export function VisualizationsSection({ profile }: VisualizationsSectionProps) {
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const {
    palette: COLORS,
    gridStroke,
    polarStroke,
    tickFill,
    labelTickFill,
    primaryAccent,
    secondaryAccent,
    negativeAccent,
    tooltipProps,
  } = getChartTheme(isDark);

  const [activeCategory, setActiveCategory] = useState<"basic" | "advanced" | "business" | "timeseries" | "geospatial">("basic");

  const { data: vizData, isLoading } = useQuery({
    queryKey: ["visualizations-suite", profile.id],
    queryFn: () => apiGet<any>(`/visualizations/all?dataset_id=${profile.id}`),
    enabled: Boolean(profile.id),
  });

  const cardClass = "border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60";
  const cardTitleClass = "font-heading text-xs font-semibold text-slate-900 dark:text-slate-200";

  return (
    <section id="visualizations" data-testid="visualizations-section" className="mt-14 scroll-mt-24">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            05 / Universal Visualization Engine ({vizData?.total_catalog_count ?? 52} Live Visuals)
          </div>
          <h2 data-testid="visualizations-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Autonomous Multi-Paradigm Visual Analytics
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            5 distinct analytical paradigms: Univariate &amp; Bivariate Basics, Advanced Multi-Dimensional Surfaces, Business Bridges &amp; Funnels, Temporal Horizons, and Geospatial Intelligence.
          </p>
        </div>

        {/* Category switcher pills */}
        <div className="flex flex-wrap gap-1.5 border border-slate-200 bg-slate-100 p-1 dark:border-slate-800 dark:bg-slate-950">
          {[
            { id: "basic", label: `Basic (${Object.keys(vizData?.basic || {}).length || 12})`, icon: BarChart3 },
            { id: "advanced", label: `Advanced (${Object.keys(vizData?.advanced || {}).length || 12})`, icon: Layers },
            { id: "business", label: `Business (${Object.keys(vizData?.business || {}).length || 10})`, icon: TrendingUp },
            { id: "timeseries", label: `Time Series (${Object.keys(vizData?.timeseries || {}).length || 10})`, icon: LineChartIcon },
            { id: "geospatial", label: `Geospatial (${Object.keys(vizData?.geospatial || {}).length || 8})`, icon: Globe },
          ].map((cat) => {
            const Icon = cat.icon;
            const active = activeCategory === cat.id;
            return (
              <button
                key={cat.id}
                data-testid={`viz-tab-${cat.id}`}
                onClick={() => setActiveCategory(cat.id as any)}
                className={`flex items-center gap-1.5 px-3 py-1.5 font-mono text-xs transition-colors ${
                  active
                    ? "bg-cyan-600 text-white font-bold dark:bg-cyan-400 dark:text-slate-950"
                    : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                }`}
              >
                <Icon size={13} />
                {cat.label}
              </button>
            );
          })}
        </div>
      </div>

      {isLoading ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Generating multi-paradigm chart matrices...
        </div>
      ) : !vizData ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Upload or select a dataset to populate the visualization engine.
        </div>
      ) : (
        <div className="space-y-6">
          {/* ======================================================== */}
          {/* 1. BASIC VISUALIZATIONS */}
          {/* ======================================================== */}
          {activeCategory === "basic" && (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {/* Histogram */}
              <div data-testid="chart-histogram" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.histogram?.title || "Histogram"}</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">HISTOGRAM</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={vizData.basic?.histogram?.data || []}>
                      <CartesianGrid stroke={gridStroke} vertical={false} />
                      <XAxis dataKey="bin" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Bar dataKey="count" fill={primaryAccent} radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Bar Chart */}
              <div data-testid="chart-barchart" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.bar_chart?.title || "Bar Distribution"}</span>
                  <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">BAR CHART</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={vizData.basic?.bar_chart?.data || []} layout="vertical">
                      <CartesianGrid stroke={gridStroke} horizontal={false} />
                      <XAxis type="number" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis dataKey="category" type="category" width={85} tick={{ fill: labelTickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Bar dataKey="value" fill={secondaryAccent} radius={[0, 2, 2, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Line Chart */}
              <div data-testid="chart-linechart" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.line_chart?.title || "Line Trend"}</span>
                  <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">LINE CHART</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={vizData.basic?.line_chart?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="index" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Line type="monotone" dataKey="value" stroke={negativeAccent} strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Pie Chart */}
              <div data-testid="chart-piechart" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.pie_chart?.title || "Pie Share"}</span>
                  <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">PIE CHART</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <PieChart>
                      <Tooltip {...tooltipProps} />
                      <Legend wrapperStyle={{ color: labelTickFill, fontSize: 10 }} iconSize={8} />
                      <Pie data={vizData.basic?.pie_chart?.data || []} dataKey="value" nameKey="name" cx="50%" cy="46%" innerRadius={36} outerRadius={64} stroke={isDark ? "#0f172a" : "#ffffff"} strokeWidth={1.5}>
                        {(vizData.basic?.pie_chart?.data || []).map((_: any, index: number) => (
                          <Cell key={index} fill={COLORS[index % COLORS.length]} />
                        ))}
                      </Pie>
                    </PieChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Area Chart */}
              <div data-testid="chart-areachart" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.area_chart?.title || "Cumulative Area"}</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">AREA CHART</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={vizData.basic?.area_chart?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="step" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Area type="monotone" dataKey="primary" stroke={primaryAccent} fill={primaryAccent} fillOpacity={0.22} />
                      <Area type="monotone" dataKey="secondary" stroke={secondaryAccent} fill={secondaryAccent} fillOpacity={0.18} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Scatter Plot */}
              <div data-testid="chart-scatterplot" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.scatter_plot?.title || "Bivariate Scatter"}</span>
                  <Badge className="border-amber-600/30 bg-amber-50 text-[9px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-300">SCATTER PLOT</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="x" name="X" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis dataKey="y" name="Y" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Scatter data={vizData.basic?.scatter_plot?.data || []} fill={isDark ? "#fbbf24" : "#d97706"} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Box Plot Details */}
              <div data-testid="chart-boxplot" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.box_plot?.title || "Box Plot"}</span>
                  <Badge className="border-slate-300 bg-slate-100 text-[9px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">BOX PLOT</Badge>
                </div>
                {vizData.basic?.box_plot?.stats && (
                  <div className="space-y-2 font-mono text-xs pt-2">
                    <div className="flex justify-between border-b border-slate-100 pb-1 text-slate-600 dark:border-slate-800 dark:text-slate-400"><span>Maximum</span><strong className="text-slate-900 dark:text-slate-200">{vizData.basic.box_plot.stats.max}</strong></div>
                    <div className="flex justify-between border-b border-slate-100 pb-1 text-slate-600 dark:border-slate-800 dark:text-slate-400"><span>Q3 (75th)</span><strong className="text-cyan-700 dark:text-cyan-300">{vizData.basic.box_plot.stats.q3}</strong></div>
                    <div className="flex justify-between border-b border-slate-100 pb-1 text-slate-600 dark:border-slate-800 dark:text-slate-400"><span>Median (Q2)</span><strong className="text-emerald-600 dark:text-emerald-400">{vizData.basic.box_plot.stats.median}</strong></div>
                    <div className="flex justify-between border-b border-slate-100 pb-1 text-slate-600 dark:border-slate-800 dark:text-slate-400"><span>Q1 (25th)</span><strong className="text-cyan-700 dark:text-cyan-300">{vizData.basic.box_plot.stats.q1}</strong></div>
                    <div className="flex justify-between text-slate-600 dark:text-slate-400"><span>Minimum</span><strong className="text-slate-900 dark:text-slate-200">{vizData.basic.box_plot.stats.min}</strong></div>
                  </div>
                )}
              </div>

              {/* Violin Plot */}
              <div data-testid="chart-violinplot" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Violin Density Summary</span>
                  <Badge className="border-slate-300 bg-slate-100 text-[9px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">VIOLIN PLOT</Badge>
                </div>
                <div className="space-y-2 pt-1 font-mono text-xs">
                  {(vizData.basic?.violin_plot?.data || []).map((v: any) => (
                    <div key={v.category} className="border border-slate-200 bg-slate-50 p-2 dark:border-slate-800/80 dark:bg-slate-950/40">
                      <div className="flex justify-between text-cyan-700 dark:text-cyan-300 font-bold"><span>{v.category}</span><span>Mean: {v.mean}</span></div>
                      <div className="mt-1 flex justify-between text-[10px] text-slate-500 dark:text-slate-400"><span>IQR: [{v.q25} .. {v.q75}]</span><span>Range: [{v.min} .. {v.max}]</span></div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Swarm & Strip Plot */}
              <div data-testid="chart-swarmplot" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>{vizData.basic?.swarm_plot?.title || "Swarm & Strip Distribution"}</span>
                  <Badge className="border-slate-300 bg-slate-100 text-[9px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">SWARM / STRIP</Badge>
                </div>
                <div className="h-52">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart margin={{ top: 10, right: 12, bottom: 4, left: -12 }}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="val" name="Value" type="number" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis dataKey="jitter" name="Band" domain={[-0.6, 0.6]} hide />
                      <Tooltip {...tooltipProps} />
                      <Scatter data={vizData.basic?.swarm_plot?.data || []} fill={primaryAccent} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Strip Scatter Summary */}
              {vizData.basic?.strip_plot?.data && (
                <div data-testid="chart-stripplot" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.basic.strip_plot.title}</span>
                    <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">STRIP PLOT</Badge>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart margin={{ top: 10, right: 12, bottom: 4, left: 4 }}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="value" type="number" name="Value" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis dataKey="category" type="category" width={74} allowDuplicatedCategory={false} tick={{ fill: labelTickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Scatter data={vizData.basic.strip_plot.data} fill={secondaryAccent} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Frequency Polygon */}
              {vizData.basic?.frequency_polygon?.data && (
                <div data-testid="chart-freq-polygon" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.basic.frequency_polygon.title}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">POLYGON</Badge>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={vizData.basic.frequency_polygon.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="midpoint" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Area type="monotone" dataKey="count" stroke={primaryAccent} fill={primaryAccent} fillOpacity={0.22} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Feature Mean Dot Plot */}
              {vizData.basic?.feature_mean_dotplot?.data && (
                <div data-testid="chart-dotplot" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.basic.feature_mean_dotplot.title}</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">DOT PLOT</Badge>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.basic.feature_mean_dotplot.data} layout="vertical">
                        <CartesianGrid stroke={gridStroke} horizontal={false} />
                        <XAxis type="number" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis dataKey="category" type="category" width={78} tick={{ fill: labelTickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={isDark ? "#34d399" : "#059669"} radius={[0, 2, 2, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ======================================================== */}
          {/* 2. ADVANCED VISUALIZATIONS */}
          {/* ======================================================== */}
          {activeCategory === "advanced" && (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {/* Radar Chart */}
              <div data-testid="chart-radar" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Multi-Axis Radar Signature</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">RADAR CHART</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <RadarChart data={vizData.advanced?.radar_chart?.data || []}>
                      <PolarGrid stroke={polarStroke} />
                      <PolarAngleAxis dataKey="metric" tick={{ fill: labelTickFill, fontSize: 10 }} />
                      <PolarRadiusAxis stroke={polarStroke} tick={{ fill: tickFill, fontSize: 9 }} />
                      <Radar name="Feature Load" dataKey="score" stroke={primaryAccent} fill={primaryAccent} fillOpacity={0.32} />
                      <Tooltip {...tooltipProps} />
                    </RadarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Bubble Chart */}
              <div data-testid="chart-bubble" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>3D Bubble Projection</span>
                  <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">BUBBLE CHART</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <ScatterChart>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="x" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis dataKey="y" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Scatter data={vizData.advanced?.bubble_chart?.data || []} fill={secondaryAccent} />
                    </ScatterChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Treemap */}
              <div data-testid="chart-treemap" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Hierarchical Treemap</span>
                  <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">TREEMAP</Badge>
                </div>
                <div className="grid grid-cols-2 gap-2 h-56 overflow-y-auto">
                  {(vizData.advanced?.treemap?.data || []).map((t: any, idx: number) => (
                    <div
                      key={t.name}
                      className="border border-slate-200 dark:border-slate-700 p-3 flex flex-col justify-between"
                      style={{ backgroundColor: `${COLORS[idx % COLORS.length]}24` }}
                    >
                      <div className="flex items-start justify-between gap-1">
                        <span className="font-heading text-xs font-bold text-slate-900 dark:text-slate-100">{t.name}</span>
                        {t.count !== undefined && (
                          <span className="font-mono text-[9px] text-slate-600 dark:text-slate-400">{t.count} rows</span>
                        )}
                      </div>
                      <span className="font-mono text-sm font-bold text-cyan-800 dark:text-cyan-200">{Number(t.size).toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* KDE Density Plot */}
              <div data-testid="chart-kde" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>KDE Density Estimation</span>
                  <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">KDE / DENSITY</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <AreaChart data={vizData.advanced?.kde_plot?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="x" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Area type="monotone" dataKey="kde" stroke={isDark ? "#34d399" : "#059669"} fill={isDark ? "#34d399" : "#059669"} fillOpacity={0.28} />
                    </AreaChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* ECDF Plot */}
              <div data-testid="chart-ecdf" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Empirical Cumulative (ECDF)</span>
                  <Badge className="border-amber-600/30 bg-amber-50 text-[9px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-300">ECDF PLOT</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={vizData.advanced?.ecdf_plot?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="value" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Line type="stepAfter" dataKey="percentile" stroke={isDark ? "#fbbf24" : "#d97706"} strokeWidth={2} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Sunburst Rings */}
              <div data-testid="chart-sunburst" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Sunburst Hierarchical Nodes</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">SUNBURST</Badge>
                </div>
                <div className="space-y-2 pt-2 font-mono text-xs">
                  {(vizData.advanced?.sunburst_chart?.data || []).slice(0, 5).map((node: any, i: number) => (
                    <div key={i} className="flex items-center justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                      <div className="flex items-center gap-1.5">
                        <span className="text-cyan-700 dark:text-cyan-300">{node.parent}</span>
                        <span className="text-slate-400 dark:text-slate-600">&gt;</span>
                        <span className="text-slate-700 dark:text-slate-300">{node.child}</span>
                      </div>
                      <span className="text-slate-600 dark:text-slate-400">{Number(node.value).toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Normal Q-Q Plot */}
              {vizData.advanced?.qq_plot?.data && (
                <div data-testid="chart-qqplot" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.advanced.qq_plot.title}</span>
                    <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">Q-Q PLOT</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="theoretical" type="number" name="Theoretical Z" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis dataKey="observed" type="number" name="Observed Z" tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Scatter data={vizData.advanced.qq_plot.data} fill={negativeAccent} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Variance Decomposition */}
              {vizData.advanced?.variance_decomposition?.data && (
                <div data-testid="chart-variance-share" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.advanced.variance_decomposition.title}</span>
                    <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">VARIANCE %</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.advanced.variance_decomposition.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 9 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={secondaryAccent} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Parametric Density Estimate */}
              {vizData.advanced?.density_plot?.data && (
                <div data-testid="chart-density" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.advanced.density_plot.title}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">GAUSSIAN PDF</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={vizData.advanced.density_plot.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="point" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Area type="monotone" dataKey="density" stroke={primaryAccent} fill={primaryAccent} fillOpacity={0.22} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Pearson Correlation Heatmap */}
              {vizData.advanced?.heatmap?.matrix && (
                <div data-testid="chart-correlation-heatmap" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.advanced.heatmap.title || "Correlation Heatmap"}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">HEATMAP</Badge>
                  </div>
                  <div className="overflow-x-auto">
                    <table className="w-full text-center font-mono text-[10px]">
                      <thead>
                        <tr>
                          <th className="p-1 text-left text-slate-400">Var</th>
                          {vizData.advanced.heatmap.columns.map((c: string) => (
                            <th key={c} className="p-1.5 text-slate-600 dark:text-slate-400 whitespace-nowrap">{c}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {vizData.advanced.heatmap.columns.map((rCol: string, rIdx: number) => (
                          <tr key={rCol}>
                            <td className="p-1.5 text-left font-bold text-slate-700 dark:text-slate-300 whitespace-nowrap">{rCol}</td>
                            {vizData.advanced.heatmap.columns.map((_: string, cIdx: number) => {
                              const v = Number(vizData.advanced.heatmap.matrix[rIdx]?.[cIdx] ?? 0);
                              const bg = v > 0.6 ? "bg-cyan-500/30 text-cyan-900 dark:text-cyan-200" : v > 0.2 ? "bg-cyan-500/15 text-cyan-800 dark:text-cyan-300" : v < -0.2 ? "bg-pink-500/20 text-pink-800 dark:text-pink-300" : "bg-slate-100 text-slate-500 dark:bg-slate-800/40 dark:text-slate-400";
                              return (
                                <td key={cIdx} className={`p-1 font-bold ${bg}`}>
                                  {v.toFixed(2)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Normalized Feature Cluster Heatmap */}
              {vizData.advanced?.cluster_heatmap?.records && (
                <div data-testid="chart-cluster-heatmap" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.advanced.cluster_heatmap.title || "Cluster Heatmap"}</span>
                    <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">CLUSTER MAP</Badge>
                  </div>
                  <div className="h-56 overflow-y-auto">
                    <table className="w-full text-center font-mono text-[9px]">
                      <thead>
                        <tr className="border-b border-slate-200 dark:border-slate-800">
                          <th className="p-1 text-left text-slate-400">Node</th>
                          {(vizData.advanced.cluster_heatmap.features || []).map((f: string) => (
                            <th key={f} className="p-1.5 text-slate-600 dark:text-slate-400 whitespace-nowrap">{f}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {(vizData.advanced.cluster_heatmap.records || []).slice(0, 10).map((rec: any) => (
                          <tr key={rec.id} className="border-b border-slate-100 dark:border-slate-800/40">
                            <td className="p-1 text-left font-bold text-cyan-700 dark:text-cyan-300">{rec.id}</td>
                            {(rec.values || []).map((val: number, vIdx: number) => {
                              const num = Number(val);
                              const bg = num > 1.0 ? "bg-cyan-500/30 text-cyan-900 dark:text-cyan-200" : num > 0 ? "bg-cyan-500/15 text-cyan-800 dark:text-cyan-300" : num < -1.0 ? "bg-pink-500/25 text-pink-800 dark:text-pink-300" : "bg-slate-100 text-slate-500 dark:bg-slate-800/40 dark:text-slate-400";
                              return (
                                <td key={vIdx} className={`p-1 font-semibold ${bg}`}>
                                  {num.toFixed(1)}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}

              {/* Bivariate Pair Plot */}
              {vizData.advanced?.pair_plot?.data && (
                <div data-testid="chart-pair-plot" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.advanced.pair_plot.title || "Bivariate Pair Dispersion"}</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">PAIR PLOT</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis
                          dataKey={vizData.advanced.pair_plot.dimensions?.[0] || "x"}
                          name={vizData.advanced.pair_plot.dimensions?.[0] || "X"}
                          tick={{ fill: tickFill, fontSize: 10 }}
                        />
                        <YAxis
                          dataKey={vizData.advanced.pair_plot.dimensions?.[1] || "y"}
                          name={vizData.advanced.pair_plot.dimensions?.[1] || "Y"}
                          tick={{ fill: tickFill, fontSize: 10 }}
                        />
                        <Tooltip {...tooltipProps} />
                        <Scatter data={vizData.advanced.pair_plot.data} fill={primaryAccent} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ======================================================== */}
          {/* 3. BUSINESS VISUALIZATIONS */}
          {/* ======================================================== */}
          {activeCategory === "business" && (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {/* Funnel Chart */}
              <div data-testid="chart-funnel" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Conversion Funnel Stages</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">FUNNEL</Badge>
                </div>
                <div className="space-y-2 pt-2">
                  {(vizData.business?.funnel_chart?.stages || []).map((stage: any, i: number) => (
                    <div key={stage.stage} className="space-y-1">
                      <div className="flex justify-between font-mono text-xs">
                        <span className="text-slate-700 dark:text-slate-300">{stage.stage}</span>
                        <span className="text-cyan-700 dark:text-cyan-300 font-bold">{stage.count.toLocaleString()}</span>
                      </div>
                      <div className="h-2 w-full bg-slate-100 overflow-hidden border border-slate-200 dark:bg-slate-950 dark:border-slate-800">
                        <div
                          className="h-full bg-cyan-600 dark:bg-cyan-400"
                          style={{ width: `${Math.max(10, 100 - i * 18)}%` }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Waterfall Chart */}
              <div data-testid="chart-waterfall" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Variance Bridge Waterfall</span>
                  <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">WATERFALL</Badge>
                </div>
                <div className="space-y-2 pt-2 font-mono text-xs">
                  {(vizData.business?.waterfall_chart?.steps || []).map((step: any) => {
                    const rawDelta = Number(step.delta);
                    const val = Object.is(rawDelta, -0) || Math.abs(rawDelta) < 1e-9 ? 0 : rawDelta;
                    const prefix = val > 0 ? "+" : "";
                    return (
                      <div key={step.step} className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                        <span className="text-slate-700 dark:text-slate-300">{step.step}</span>
                        <span className={`font-bold ${val >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-pink-600 dark:text-pink-400"}`}>
                          {prefix}{val.toLocaleString()}
                        </span>
                      </div>
                    );
                  })}
                </div>
              </div>

              {/* Pareto 80/20 Chart */}
              <div data-testid="chart-pareto" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Pareto 80/20 Distribution</span>
                  <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">PARETO</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={vizData.business?.pareto_chart?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 9 }} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                      <Tooltip {...tooltipProps} />
                      <Bar dataKey="value" fill={negativeAccent} radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Sankey Flow */}
              <div data-testid="chart-sankey" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Dataflow Sankey Routing</span>
                  <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">SANKEY</Badge>
                </div>
                <div className="space-y-2 pt-2 font-mono text-xs">
                  {(vizData.business?.sankey_diagram?.links || []).map((link: any, i: number) => (
                    <div key={i} className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                      <div className="flex items-center gap-1.5">
                        <span className="text-slate-700 dark:text-slate-300">{link.source}</span>
                        <span className="text-cyan-600 dark:text-cyan-400">&rarr;</span>
                        <span className="text-emerald-700 dark:text-emerald-300">{link.target}</span>
                      </div>
                      <span className="font-bold text-slate-900 dark:text-slate-200">{link.value.toLocaleString()}</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Customer Segmentation */}
              <div data-testid="chart-segmentation" className={`${cardClass} sm:col-span-2`}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Multi-Tier Behavioral Customer Segmentation</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">RFM TIERS</Badge>
                </div>
                <div className="grid gap-2 sm:grid-cols-2 pt-2">
                  {(vizData.business?.customer_segmentation?.segments || []).map((seg: any) => (
                    <div key={seg.tier} className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/40" style={{ borderLeftColor: seg.color, borderLeftWidth: 3 }}>
                      <div className="flex justify-between font-mono text-xs">
                        <span className="font-bold text-slate-900 dark:text-slate-200">{seg.tier}</span>
                        <span className="text-cyan-700 dark:text-cyan-300">{seg.share}</span>
                      </div>
                      <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400 leading-snug">{seg.characteristics}</p>
                    </div>
                  ))}
                </div>
              </div>

              {/* Cohort Retention Decay */}
              {vizData.business?.cohort_retention?.data && (
                <div data-testid="chart-cohort-retention" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.business.cohort_retention.title}</span>
                    <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">COHORT</Badge>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={vizData.business.cohort_retention.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis domain={[0, 100]} tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Area type="monotone" dataKey="value" stroke={secondaryAccent} fill={secondaryAccent} fillOpacity={0.24} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Decile Lift */}
              {vizData.business?.decile_lift?.data && (
                <div data-testid="chart-decile-lift" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.business.decile_lift.title}</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">DECILE LIFT</Badge>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.business.decile_lift.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={isDark ? "#34d399" : "#059669"} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Category Efficiency */}
              {vizData.business?.category_efficiency?.data && (
                <div data-testid="chart-category-eff" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.business.category_efficiency.title}</span>
                    <Badge className="border-amber-600/30 bg-amber-50 text-[9px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-300">EFFICIENCY</Badge>
                  </div>
                  <div className="h-52">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.business.category_efficiency.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={primaryAccent} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Executive KPI Scorecard */}
              {vizData.business?.kpi_dashboard && (
                <div data-testid="chart-kpi-scorecard" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.business.kpi_dashboard.title || "Executive KPI Scorecard"}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">KPIS</Badge>
                  </div>
                  <div className="grid grid-cols-2 gap-2 pt-1 font-mono">
                    {(vizData.business.kpi_dashboard.kpis || []).map((kpi: any, idx: number) => (
                      <div key={idx} className="border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/40">
                        <div className="text-[10px] text-slate-500 dark:text-slate-400 whitespace-normal break-words">{kpi.metric}</div>
                        <div className="text-sm font-bold text-slate-900 dark:text-slate-100 mt-0.5">{kpi.value}</div>
                        <div className="text-[10px] text-cyan-600 dark:text-cyan-400 font-semibold">{kpi.trend}</div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* Financial Value Realization / Revenue Analysis */}
              {vizData.business?.revenue_analysis && (
                <div data-testid="chart-revenue-analysis" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.business.revenue_analysis.title || "Financial Value Realization"}</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">REVENUE</Badge>
                  </div>
                  <div className="space-y-2 pt-1 font-mono text-xs">
                    <div className="flex justify-between border-b border-slate-100 pb-2 dark:border-slate-800">
                      <span className="text-slate-600 dark:text-slate-400">Total Volume</span>
                      <span className="font-bold text-emerald-600 dark:text-emerald-400">
                        {typeof vizData.business.revenue_analysis.total_volume === "number" ? Number(vizData.business.revenue_analysis.total_volume).toLocaleString() : String(vizData.business.revenue_analysis.total_volume ?? "—")}
                      </span>
                    </div>
                    <div className="flex justify-between border-b border-slate-100 pb-2 dark:border-slate-800">
                      <span className="text-slate-600 dark:text-slate-400">Mean Transaction</span>
                      <span className="font-bold text-cyan-700 dark:text-cyan-300">
                        {typeof vizData.business.revenue_analysis.mean_transaction === "number" ? Number(vizData.business.revenue_analysis.mean_transaction).toFixed(2) : String(vizData.business.revenue_analysis.mean_transaction ?? "—")}
                      </span>
                    </div>
                    <div className="flex justify-between border-b border-slate-100 pb-2 dark:border-slate-800">
                      <span className="text-slate-600 dark:text-slate-400">Top Decile Yield (90th)</span>
                      <span className="font-bold text-indigo-600 dark:text-indigo-300">
                        {typeof vizData.business.revenue_analysis.top_decile_yield === "number" ? Number(vizData.business.revenue_analysis.top_decile_yield).toFixed(2) : String(vizData.business.revenue_analysis.top_decile_yield ?? "—")}
                      </span>
                    </div>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ======================================================== */}
          {/* 4. TIME SERIES VISUALIZATIONS */}
          {/* ======================================================== */}
          {activeCategory === "timeseries" && (
            <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
              {/* Trend Analysis */}
              <div data-testid="chart-trend" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Secular Trend Decomposition</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">TREND</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={vizData.timeseries?.trend_analysis?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="t" tick={{ fill: tickFill, fontSize: 10 }} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                      <Tooltip {...tooltipProps} />
                      <Line type="monotone" dataKey="raw" stroke={tickFill} dot={false} strokeDasharray="3 3" />
                      <Line type="monotone" dataKey="trend" stroke={primaryAccent} strokeWidth={2.5} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* 10-Step Forecast Horizon with 95% CI */}
              <div data-testid="chart-forecast" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>10-Horizon Forecast with 95% CI</span>
                  <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">FORECAST</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={vizData.timeseries?.forecast_graphs?.forecast || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="horizon" tick={{ fill: tickFill, fontSize: 10 }} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                      <Tooltip {...tooltipProps} />
                      <Line type="monotone" dataKey="ci_upper" stroke={polarStroke} strokeDasharray="4 4" dot={false} />
                      <Line type="monotone" dataKey="predicted" stroke={isDark ? "#34d399" : "#059669"} strokeWidth={2.5} dot={true} />
                      <Line type="monotone" dataKey="ci_lower" stroke={polarStroke} strokeDasharray="4 4" dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Moving Averages */}
              <div data-testid="chart-ma" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Dual-Horizon Moving Averages</span>
                  <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">ROLLING MA</Badge>
                </div>
                <div className="h-56">
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={vizData.timeseries?.moving_average?.data || []}>
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="step" tick={{ fill: tickFill, fontSize: 10 }} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                      <Tooltip {...tooltipProps} />
                      <Line type="monotone" dataKey="actual" stroke={tickFill} dot={false} />
                      <Line type="monotone" dataKey="ma_short" stroke={primaryAccent} dot={false} />
                      <Line type="monotone" dataKey="ma_long" stroke={negativeAccent} dot={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              </div>

              {/* Lag Autocorrelation */}
              <div data-testid="chart-lag" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Autocorrelation Lag Function (ACF)</span>
                  <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">LAG ACF</Badge>
                </div>
                <div className="grid grid-cols-4 gap-2 pt-2">
                  {(vizData.timeseries?.lag_analysis?.data || []).map((l: any) => (
                    <div key={l.lag} className="border border-slate-200 bg-slate-50 p-2 text-center dark:border-slate-800 dark:bg-slate-950/40">
                      <div className="font-mono text-[10px] text-slate-500 dark:text-slate-400">{l.lag}</div>
                      <div className="mt-0.5 font-heading text-xs font-bold text-cyan-700 dark:text-cyan-300">{l.autocorr}</div>
                    </div>
                  ))}
                </div>
              </div>

              {/* EWMA Process Control */}
              {vizData.timeseries?.ewma_control?.data && (
                <div data-testid="chart-ewma" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.timeseries.ewma_control.title}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">EWMA SPC</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={vizData.timeseries.ewma_control.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="step" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Line type="monotone" dataKey="ucl" stroke={polarStroke} strokeDasharray="3 3" dot={false} />
                        <Line type="monotone" dataKey="ewma" stroke={primaryAccent} strokeWidth={2.2} dot={false} />
                        <Line type="monotone" dataKey="lcl" stroke={polarStroke} strokeDasharray="3 3" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* First-Difference Momentum */}
              {vizData.timeseries?.diff_momentum?.data && (
                <div data-testid="chart-momentum" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.timeseries.diff_momentum.title}</span>
                    <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">MOMENTUM Δ</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.timeseries.diff_momentum.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="step" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={negativeAccent} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* CUSUM Trajectory */}
              {vizData.timeseries?.cumulative_cusum?.data && (
                <div data-testid="chart-cusum" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.timeseries.cumulative_cusum.title}</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">CUSUM</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={vizData.timeseries.cumulative_cusum.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="step" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Area type="monotone" dataKey="value" stroke={isDark ? "#34d399" : "#059669"} fill={isDark ? "#34d399" : "#059669"} fillOpacity={0.22} />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Seasonality Pattern */}
              {vizData.timeseries?.seasonality_analysis?.data && (
                <div data-testid="chart-seasonality" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.timeseries.seasonality_analysis.title}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">FOURIER CYCLE</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={vizData.timeseries.seasonality_analysis.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="period" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Line type="monotone" dataKey="seasonal_component" stroke={primaryAccent} strokeWidth={2.2} dot={true} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Rolling Volatility & Mean Spread */}
              {vizData.timeseries?.rolling_statistics?.data && (
                <div data-testid="chart-rolling-stats" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.timeseries.rolling_statistics.title}</span>
                    <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">ROLLING STATS</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={vizData.timeseries.rolling_statistics.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="point" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Line type="monotone" dataKey="rolling_mean" name="Rolling Mean" stroke={primaryAccent} strokeWidth={2} dot={false} />
                        <Line type="monotone" dataKey="rolling_std" name="Rolling Std" stroke={secondaryAccent} strokeDasharray="3 3" dot={false} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Horizon Half-Split Distribution Shift */}
              {vizData.timeseries?.distribution_shift?.data && (
                <div data-testid="chart-distribution-shift" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.timeseries.distribution_shift.title}</span>
                    <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">TEMPORAL SHIFT</Badge>
                  </div>
                  <div className="h-56">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.timeseries.distribution_shift.data}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="first_half" name="Early Horizon" fill={primaryAccent} radius={[2, 2, 0, 0]} />
                        <Bar dataKey="second_half" name="Recent Horizon" fill={negativeAccent} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}

          {/* ======================================================== */}
          {/* 5. GEOSPATIAL VISUALIZATIONS */}
          {/* ======================================================== */}
          {activeCategory === "geospatial" && (
            <div className="grid gap-4 sm:grid-cols-2">
              <div data-testid="chart-geo-scatter" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Global Hub Lat/Lon Coordinates</span>
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">GEO SCATTER</Badge>
                </div>
                <div className="space-y-2 pt-2 font-mono text-xs">
                  {(vizData.geospatial?.geo_scatter?.points || []).map((pt: any, i: number) => (
                    <div key={i} className="flex justify-between border-b border-slate-100 pb-2 dark:border-slate-800">
                      <div className="flex items-center gap-2">
                        <Compass size={14} className="text-cyan-700 dark:text-cyan-300" />
                        <span className="text-slate-800 dark:text-slate-200">{pt.region || `Node-${i+1}`}</span>
                      </div>
                      <span className="text-slate-500 dark:text-slate-400">[{pt.lat.toFixed(2)}, {pt.lon.toFixed(2)}]</span>
                    </div>
                  ))}
                </div>
              </div>

              <div data-testid="chart-choropleth" className={cardClass}>
                <div className="mb-3 flex items-center justify-between">
                  <span className={cardTitleClass}>Choropleth Country Density Weights</span>
                  <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">CHOROPLETH</Badge>
                </div>
                <div className="h-36 mb-3">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={vizData.geospatial?.choropleth?.regions || []}>
                      <CartesianGrid stroke={gridStroke} vertical={false} />
                      <XAxis dataKey="code" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Bar dataKey="value" fill={primaryAccent} radius={[2, 2, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
                <div className="space-y-1.5 font-mono text-xs">
                  {(vizData.geospatial?.choropleth?.regions || []).map((r: any) => (
                    <div key={r.code} className="flex justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800">
                      <span className="text-slate-800 dark:text-slate-200">{r.country} ({r.code})</span>
                      <span className="text-cyan-700 dark:text-cyan-300 font-bold">{r.value.toLocaleString()} units</span>
                    </div>
                  ))}
                </div>
              </div>

              {/* Territory YoY Expansion */}
              {vizData.geospatial?.territory_growth?.data && (
                <div data-testid="chart-territory-growth" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.geospatial.territory_growth.title}</span>
                    <Badge className="border-indigo-600/30 bg-indigo-50 text-[9px] text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300">GROWTH YOY</Badge>
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.geospatial.territory_growth.data}>
                        <CartesianGrid stroke={gridStroke} vertical={false} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 9 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={secondaryAccent} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Edge POP Latency & Throughput */}
              {vizData.geospatial?.hub_latency?.data && (
                <div data-testid="chart-hub-latency" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.geospatial.hub_latency.title}</span>
                    <Badge className="border-amber-600/30 bg-amber-50 text-[9px] text-amber-800 dark:border-amber-400/30 dark:bg-amber-400/10 dark:text-amber-300">EDGE POP (ms)</Badge>
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.geospatial.hub_latency.data}>
                        <CartesianGrid stroke={gridStroke} vertical={false} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 9 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" fill={isDark ? "#fbbf24" : "#d97706"} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Location Intelligence Dashboard */}
              {vizData.geospatial?.location_intelligence_dashboard && (
                <div data-testid="chart-location-dashboard" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.geospatial.location_intelligence_dashboard.title || "Territory Performance Matrix"}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">INTEL</Badge>
                  </div>
                  <div className="space-y-2 pt-1 font-mono text-xs">
                    <div className="border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/40">
                      <div className="text-[10px] text-slate-500">Top Market</div>
                      <div className="font-bold text-cyan-700 dark:text-cyan-300 mt-0.5">{vizData.geospatial.location_intelligence_dashboard.top_market}</div>
                    </div>
                    <div className="border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/40">
                      <div className="text-[10px] text-slate-500">Highest Growth Territory</div>
                      <div className="font-bold text-emerald-600 dark:text-emerald-400 mt-0.5">{vizData.geospatial.location_intelligence_dashboard.highest_growth_territory}</div>
                    </div>
                    <div className="border border-slate-200 bg-slate-50 p-2.5 dark:border-slate-800 dark:bg-slate-950/40">
                      <div className="text-[10px] text-slate-500">Coverage Index</div>
                      <div className="font-bold text-indigo-600 dark:text-indigo-300 mt-0.5">{vizData.geospatial.location_intelligence_dashboard.coverage_index}</div>
                    </div>
                  </div>
                </div>
              )}

              {/* Continental Workload Share */}
              {vizData.geospatial?.continent_share?.data && (
                <div data-testid="chart-continent-share" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.geospatial.continent_share.title}</span>
                    <Badge className="border-pink-600/30 bg-pink-50 text-[9px] text-pink-800 dark:border-pink-400/30 dark:bg-pink-400/10 dark:text-pink-300">CONTINENTS</Badge>
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <PieChart>
                        <Tooltip {...tooltipProps} />
                        <Pie
                          data={vizData.geospatial.continent_share.data}
                          dataKey="value"
                          nameKey="name"
                          cx="50%"
                          cy="50%"
                          outerRadius={55}
                          label={({ name, percent }: any) => `${name} ${(percent * 100).toFixed(0)}%`}
                        >
                          {vizData.geospatial.continent_share.data.map((_: any, index: number) => (
                            <Cell key={`cell-${index}`} fill={COLORS[index % COLORS.length]} />
                          ))}
                        </Pie>
                      </PieChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Regional Target Penetration */}
              {vizData.geospatial?.market_penetration?.data && (
                <div data-testid="chart-market-penetration" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.geospatial.market_penetration.title}</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-800 dark:border-emerald-400/30 dark:bg-emerald-400/10 dark:text-emerald-300">PENETRATION</Badge>
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.geospatial.market_penetration.data}>
                        <CartesianGrid stroke={gridStroke} vertical={false} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 9 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="actual" name="Actual %" fill={primaryAccent} radius={[2, 2, 0, 0]} />
                        <Bar dataKey="target" name="Target %" fill={secondaryAccent} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}

              {/* Inter-Region Replication Corridor */}
              {vizData.geospatial?.corridor_throughput?.data && (
                <div data-testid="chart-corridor-throughput" className={cardClass}>
                  <div className="mb-3 flex items-center justify-between">
                    <span className={cardTitleClass}>{vizData.geospatial.corridor_throughput.title}</span>
                    <Badge className="border-cyan-600/30 bg-cyan-50 text-[9px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">THROUGHPUT</Badge>
                  </div>
                  <div className="h-44">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart data={vizData.geospatial.corridor_throughput.data}>
                        <CartesianGrid stroke={gridStroke} vertical={false} />
                        <XAxis dataKey="category" tick={{ fill: tickFill, fontSize: 9 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Bar dataKey="value" name="GB/hr" fill={primaryAccent} radius={[2, 2, 0, 0]} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </section>
  );
}

