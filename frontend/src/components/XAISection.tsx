import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import {
  Activity,
  Eye,
  GitCommit,
  Layers,
  Sparkles,
  Zap,
} from "@/lib/lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "@/lib/recharts";
import { apiGet } from "@/lib/api";
import { getChartTheme } from "@/lib/chart-theme";
import { useTheme } from "@/lib/theme-context";
import type { DatasetProfile, LIMEExplanation, SHAPExplanation } from "@/types/analytics";

interface XAISectionProps {
  profile: DatasetProfile;
}

export function XAISection({ profile }: XAISectionProps) {
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const { gridStroke, tickFill, labelTickFill, primaryAccent, secondaryAccent, negativeAccent, tooltipProps } = getChartTheme(isDark);

  const [activeTab, setActiveTab] = useState<"shap_global" | "beeswarm" | "waterfall" | "force" | "lime" | "pdp">("beeswarm");

  const { data: xaiData, isLoading } = useQuery({
    queryKey: ["xai-suite", profile.id],
    queryFn: () => apiGet<any>(`/explainability/xai?dataset_id=${profile.id}`),
    enabled: Boolean(profile.id),
  });

  const shap: SHAPExplanation | undefined = xaiData?.shap;
  const lime: LIMEExplanation[] = xaiData?.lime || [];

  const cardClass = "border border-slate-200 bg-white p-6 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60";
  const cardHeaderClass = "mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-slate-800";

  return (
    <section id="xai" data-testid="xai-section" className="mt-14 scroll-mt-24">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            07 / Explainable AI (XAI) Suite
          </div>
          <h2 data-testid="xai-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Model Interpretability &amp; Decision Attribution
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Shapley values (SHAP Summary, Beeswarm, Waterfall, Dependence, Force), LIME local linear surrogates, and Partial Dependence (PDP / ICE).
          </p>
        </div>

        {/* Tab switcher */}
        <div className="flex flex-wrap gap-1.5 border border-slate-200 bg-slate-100 p-1 dark:border-slate-800 dark:bg-slate-950">
          {[
            { id: "beeswarm", label: "SHAP Beeswarm" },
            { id: "waterfall", label: "SHAP Waterfall" },
            { id: "force", label: "SHAP Force Plot" },
            { id: "lime", label: "LIME Local Explanation" },
            { id: "pdp", label: "PDP & ICE Curves" },
            { id: "shap_global", label: "Permutation Ranking" },
          ].map((tab) => {
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                data-testid={`xai-tab-${tab.id}`}
                onClick={() => setActiveTab(tab.id as any)}
                className={`px-3 py-1 font-mono text-xs transition-colors ${
                  active
                    ? "bg-cyan-600 text-white font-bold dark:bg-cyan-400 dark:text-slate-950"
                    : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                }`}
              >
                {tab.label}
              </button>
            );
          })}
        </div>
      </div>

      {isLoading ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Calculating TreeSHAP game-theoretic Shapley attributions...
        </div>
      ) : !xaiData ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          No explainability data available.
        </div>
      ) : (
        <div className="space-y-6">
          {/* ======================================================== */}
          {/* 1. SHAP BEESWARM PLOT */}
          {/* ======================================================== */}
          {activeTab === "beeswarm" && shap && (
            <div data-testid="shap-beeswarm-card" className={cardClass}>
              <div className={cardHeaderClass}>
                <div>
                  <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                    <Sparkles size={16} className="text-cyan-700 dark:text-cyan-300" />
                    SHAP Beeswarm Impact Distribution
                  </h3>
                  <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                    Horizontal position = SHAP impact on model output. Color intensity = Feature magnitude.
                  </p>
                </div>
                <div className="flex items-center gap-3 font-mono text-[11px]">
                  <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-cyan-600 dark:bg-cyan-400" /> Low Feature Value</span>
                  <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-pink-600 dark:bg-pink-400" /> High Feature Value</span>
                </div>
              </div>

              <div className="h-72">
                <ResponsiveContainer width="100%" height="100%">
                  <ScatterChart margin={{ top: 20, right: 24, bottom: 20, left: 20 }}>
                    <CartesianGrid stroke={gridStroke} />
                    <XAxis
                      dataKey="shap_value"
                      type="number"
                      domain={["auto", "auto"]}
                      name="SHAP Value"
                      tickFormatter={(v) => Number(v).toFixed(2)}
                      tick={{ fill: tickFill, fontSize: 10 }}
                    />
                    <YAxis
                      dataKey="feature"
                      type="category"
                      allowDuplicatedCategory={false}
                      width={115}
                      tick={{ fill: labelTickFill, fontSize: 10 }}
                    />
                    <ZAxis range={[48, 48]} />
                    <ReferenceLine x={0} stroke={gridStroke} strokeDasharray="4 4" />
                    <Tooltip
                      {...tooltipProps}
                      formatter={(val: any, name: any) => [
                        typeof val === "number" ? val.toFixed(4) : val,
                        name === "shap_value" ? "SHAP Delta" : name,
                      ]}
                    />
                    <Scatter data={shap.beeswarm_sample}>
                      {shap.beeswarm_sample.map((pt, index) => (
                        <Cell
                          key={index}
                          fill={pt.feature_value_normalized > 0.5 ? negativeAccent : primaryAccent}
                          fillOpacity={0.85}
                        />
                      ))}
                    </Scatter>
                  </ScatterChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}

          {/* ======================================================== */}
          {/* 2. SHAP WATERFALL BREAKDOWN (INSTANCE LEVEL) */}
          {/* ======================================================== */}
          {activeTab === "waterfall" && shap?.waterfall_sample && (
            <div data-testid="shap-waterfall-card" className={cardClass}>
              <div className={cardHeaderClass}>
                <div>
                  <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                    <GitCommit size={16} className="text-cyan-700 dark:text-cyan-300" />
                    SHAP Waterfall Prediction Breakdown (Individual Sample)
                  </h3>
                  <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                    Baseline Expected Output E[f(X)] = <strong className="text-slate-900 dark:text-slate-200">{shap.waterfall_sample.base_value}</strong> &rarr; Final Prediction f(x) = <strong className="text-cyan-700 dark:text-cyan-300">{shap.waterfall_sample.prediction_value}</strong>
                  </p>
                </div>
              </div>

              <div className="space-y-3 pt-2">
                {(() => {
                  const maxAbsContrib = Math.max(
                    1e-6,
                    ...shap.waterfall_sample.features.map((f) => Math.abs(f.contribution))
                  );
                  return shap.waterfall_sample.features.map((item, idx) => {
                    const isPositive = item.contribution >= 0;
                    const barWidthPct = Math.max(6, Math.min(100, (Math.abs(item.contribution) / maxAbsContrib) * 100));
                    return (
                      <div key={idx} className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800/80 dark:bg-slate-950/40">
                        <div className="flex items-center justify-between font-mono text-xs">
                          <div className="flex items-center gap-2">
                            <span className="font-bold text-slate-900 dark:text-slate-200">{item.feature}</span>
                            <span className="text-slate-500">= {item.actual_value}</span>
                          </div>
                          <div className="flex items-center gap-3">
                            <span className={`font-bold ${isPositive ? "text-emerald-600 dark:text-emerald-400" : "text-pink-600 dark:text-pink-400"}`}>
                              {isPositive ? `+${item.contribution}` : item.contribution}
                            </span>
                            <span className="text-slate-500 text-[10px]">Total: {item.running_total}</span>
                          </div>
                        </div>
                        <div className="mt-2 h-1.5 w-full bg-slate-200 dark:bg-slate-900 overflow-hidden">
                          <div
                            className={`h-full ${isPositive ? "bg-emerald-500 dark:bg-emerald-400" : "bg-pink-500 dark:bg-pink-400"}`}
                            style={{ width: `${barWidthPct}%` }}
                          />
                        </div>
                      </div>
                    );
                  });
                })()}
              </div>
            </div>
          )}

          {/* ======================================================== */}
          {/* 3. SHAP FORCE PLOT */}
          {/* ======================================================== */}
          {activeTab === "force" && shap?.force_plot && (
            <div data-testid="shap-force-card" className={cardClass}>
              <div className="mb-4 border-b border-slate-200 pb-3 dark:border-slate-800">
                <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <Activity size={16} className="text-cyan-700 dark:text-cyan-300" />
                  SHAP Force Vector Plot
                </h3>
                <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                  Visualizing competing positive push forces (driving prediction higher) vs negative drag forces.
                </p>
              </div>

              <div className="p-4 bg-slate-50 border border-slate-200 dark:bg-slate-950 dark:border-slate-800 flex items-center justify-center gap-2">
                <div className="flex-1 bg-pink-50 border border-pink-300 p-3 text-right dark:bg-pink-500/20 dark:border-pink-500/40">
                  <div className="font-mono text-[10px] text-pink-700 dark:text-pink-300 uppercase">Push Higher (&uarr;)</div>
                  <div className="font-heading text-sm font-bold text-pink-900 dark:text-pink-200">
                    {shap.force_plot.positive_forces.map((f) => f.feature).join(", ")}
                  </div>
                </div>
                <div className="px-4 text-center font-mono">
                  <div className="text-[10px] text-slate-500">Output</div>
                  <div className="font-heading text-lg font-bold text-cyan-700 dark:text-cyan-300">{shap.force_plot.target_value}</div>
                </div>
                <div className="flex-1 bg-cyan-50 border border-cyan-300 p-3 text-left dark:bg-cyan-500/20 dark:border-cyan-500/40">
                  <div className="font-mono text-[10px] text-cyan-700 dark:text-cyan-300 uppercase">Push Lower (&darr;)</div>
                  <div className="font-heading text-sm font-bold text-cyan-900 dark:text-cyan-200">
                    {shap.force_plot.negative_forces.map((f) => f.feature).join(", ")}
                  </div>
                </div>
              </div>
            </div>
          )}

          {/* ======================================================== */}
          {/* 4. LIME LOCAL INSTANCE EXPLANATIONS */}
          {/* ======================================================== */}
          {activeTab === "lime" && (
            <div data-testid="lime-card" className={cardClass}>
              <div className="mb-4 border-b border-slate-200 pb-3 dark:border-slate-800">
                <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <Eye size={16} className="text-cyan-700 dark:text-cyan-300" />
                  LIME (Local Interpretable Model-Agnostic Explanations)
                </h3>
                <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                  Local decision boundary approximation for individual sample instances.
                </p>
              </div>

              <div className="grid gap-4 sm:grid-cols-2">
                {lime.map((inst) => (
                  <div key={inst.instance_index} className="border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-950/60">
                    <div className="flex items-center justify-between border-b border-slate-200 pb-2 font-mono text-xs dark:border-slate-800">
                      <span className="font-bold text-slate-900 dark:text-slate-200">Instance #{inst.instance_index + 1}</span>
                      <span className="text-cyan-700 dark:text-cyan-300">Predicted: {String(inst.predicted_value)}</span>
                    </div>
                    <div className="mt-3 space-y-2">
                      {inst.features.map((feat, idx) => (
                        <div key={idx} className="flex items-center justify-between font-mono text-[11px]">
                          <span className="text-slate-700 dark:text-slate-300">{feat.rule}</span>
                          <span className={`font-bold ${feat.weight >= 0 ? "text-emerald-600 dark:text-emerald-400" : "text-pink-600 dark:text-pink-400"}`}>
                            {feat.weight >= 0 ? `+${feat.weight}` : feat.weight}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}

          {/* ======================================================== */}
          {/* 5. PDP & ICE CURVES */}
          {/* ======================================================== */}
          {activeTab === "pdp" && xaiData.partial_dependence && (
            <div data-testid="pdp-card" className={cardClass}>
              <div className="mb-4 border-b border-slate-200 pb-3 dark:border-slate-800">
                <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <Layers size={16} className="text-cyan-700 dark:text-cyan-300" />
                  Partial Dependence Plot (PDP) &amp; Individual Conditional Expectation (ICE)
                </h3>
                <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                  Marginal effect of the lead feature on target prediction across its entire value range.
                </p>
              </div>

              <div className="h-64">
                {xaiData.partial_dependence.length > 0 ? (
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart
                      data={xaiData.partial_dependence.map((pt: any, i: number) => ({
                        ...pt,
                        instance_1: xaiData.ice_curves?.[i]?.instance_1,
                        instance_2: xaiData.ice_curves?.[i]?.instance_2,
                      }))}
                    >
                      <CartesianGrid stroke={gridStroke} />
                      <XAxis dataKey="grid_value" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: tickFill, fontSize: 10 }} />
                      <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                      <Tooltip {...tooltipProps} />
                      <Line type="monotone" dataKey="average_pdp" name="Average PDP" stroke={primaryAccent} strokeWidth={3} dot={true} />
                      {xaiData.ice_curves?.length > 0 && (
                        <>
                          <Line type="monotone" dataKey="instance_1" name="ICE Instance #1" stroke={secondaryAccent} strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                          <Line type="monotone" dataKey="instance_2" name="ICE Instance #2" stroke={negativeAccent} strokeWidth={1.5} strokeDasharray="4 4" dot={false} />
                        </>
                      )}
                    </LineChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center font-mono text-xs text-slate-500">
                    Dataset requires at least 10 rows with numeric features for Partial Dependence curves.
                  </div>
                )}
              </div>
            </div>
          )}

          {/* ======================================================== */}
          {/* 6. PERMUTATION IMPORTANCE */}
          {/* ======================================================== */}
          {activeTab === "shap_global" && xaiData.permutation_importance && (
            <div data-testid="permutation-importance-card" className={cardClass}>
              <div className="mb-4 border-b border-slate-200 pb-3 dark:border-slate-800">
                <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <Zap size={16} className="text-cyan-700 dark:text-cyan-300" />
                  Permutation Feature Importance (Cross-Validation Tested)
                </h3>
                <p className="font-mono text-xs text-slate-600 dark:text-slate-400">
                  Performance drop when feature values are randomly shuffled (higher drop = critical feature).
                </p>
              </div>

              <div className="h-64">
                <ResponsiveContainer width="100%" height="100%">
                  <BarChart data={xaiData.permutation_importance} layout="vertical">
                    <CartesianGrid stroke={gridStroke} horizontal={false} />
                    <XAxis type="number" tick={{ fill: tickFill, fontSize: 10 }} />
                    <YAxis dataKey="feature" type="category" width={115} tick={{ fill: labelTickFill, fontSize: 10 }} />
                    <Tooltip {...tooltipProps} />
                    <Bar dataKey="importance_mean" fill={secondaryAccent} radius={[0, 2, 2, 0]} />
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}

