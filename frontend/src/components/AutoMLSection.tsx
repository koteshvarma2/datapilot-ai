import { useEffect, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Award,
  BarChart2,
  BrainCircuit,
  Play,
  RefreshCw,
} from "@/lib/lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "@/lib/recharts";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { ApiError, apiGet, apiPost } from "@/lib/api";
import { getChartTheme } from "@/lib/chart-theme";
import { useTheme } from "@/lib/theme-context";
import type { AutoMLPredictionsResponse, AutoMLRun, DatasetProfile } from "@/types/analytics";

interface AutoMLSectionProps {
  profile: DatasetProfile;
}

export function AutoMLSection({ profile }: AutoMLSectionProps) {
  const queryClient = useQueryClient();
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const [selectedModel, setSelectedModel] = useState<string | null>(null);
  const [predRowLimit, setPredRowLimit] = useState<number>(25);
  const [predColLimit, setPredColLimit] = useState<number>(5);

  useEffect(() => {
    setSelectedModel(null);
  }, [profile.id]);

  const { gridStroke, tickFill, labelTickFill, primaryAccent, tooltipProps } = getChartTheme(isDark);

  const { data: runData, isLoading } = useQuery({
    queryKey: ["automl-run", profile.id],
    queryFn: () => apiGet<AutoMLRun>(`/automl/latest?dataset_id=${profile.id}`),
    enabled: Boolean(profile.id),
  });

  const { data: predictionsData, isLoading: loadingPredictions } = useQuery({
    queryKey: ["automl-predictions", profile.id, runData?.id],
    queryFn: () =>
      apiGet<AutoMLPredictionsResponse>(
        `/automl/predictions?dataset_id=${profile.id}&problem_type=${encodeURIComponent(profile.detected_problem_type || "Auto")}`
      ),
    enabled: Boolean(profile.id && runData),
  });

  const totalPredRows = predictionsData?.rows.length ?? 0;
  const totalPredCols = predictionsData?.feature_columns.length ?? 0;
  const effectivePredRowLimit = predRowLimit <= 0 ? totalPredRows : Math.min(predRowLimit, totalPredRows);
  const effectivePredColLimit = predColLimit <= 0 ? totalPredCols : Math.min(predColLimit, totalPredCols);
  const visiblePredRows = predictionsData ? predictionsData.rows.slice(0, effectivePredRowLimit) : [];
  const visiblePredCols = predictionsData ? predictionsData.feature_columns.slice(0, effectivePredColLimit) : [];

  const runMutation = useMutation({
    mutationFn: () => apiPost<AutoMLRun>("/automl/run", { dataset_id: profile.id, problem_type: profile.detected_problem_type }),
    onSuccess: (data) => {
      queryClient.setQueryData(["automl-run", profile.id], data);
      queryClient.invalidateQueries({ queryKey: ["automl-predictions", profile.id] });
      setSelectedModel(null);
      toast.success("AutoML Run Completed!", {
        description: `Trained ${data.leaderboard.length} models. Champion: ${data.best_model}`,
      });
    },
    onError: (err) => {
      const detail =
        err instanceof ApiError &&
        typeof err.body === "object" &&
        err.body !== null &&
        "detail" in err.body
          ? String((err.body as { detail?: unknown }).detail)
          : err instanceof Error
            ? err.message
            : "Backend request did not complete.";
      toast.error("AutoML execution failed.", { description: detail });
    },
  });

  const best = runData?.leaderboard?.[0];
  const activeModel = runData?.leaderboard.find((m) => m.model_name === (selectedModel || runData?.best_model)) || best;

  return (
    <section id="automl" data-testid="automl-section" className="mt-14 scroll-mt-24">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            06 / AutoML Benchmark &amp; Hyperparameter Tuning
          </div>
          <h2 data-testid="automl-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Multi-Model Leaderboard &amp; Model Selection
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Automated training across 20+ architectures: XGBoost, LightGBM, CatBoost, Ensembles, Neural Networks &amp; SVMs.
          </p>
        </div>

        <Button
          data-testid="retrigger-automl-button"
          onClick={() => runMutation.mutate()}
          disabled={runMutation.isPending || isLoading}
          className="bg-cyan-600 font-bold text-white hover:bg-cyan-700 shadow-sm dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300 dark:shadow-[0_0_18px_rgba(0,242,254,0.2)]"
        >
          {runMutation.isPending ? <RefreshCw size={15} className="mr-2 animate-spin" /> : <Play size={15} className="mr-2" />}
          {runMutation.isPending ? "Training 20+ Models..." : "Train & Tune All Models"}
        </Button>
      </div>

      {isLoading ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Training models &amp; evaluating cross-validation metrics...
        </div>
      ) : !runData ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Click &quot;Train &amp; Tune All Models&quot; to begin the automated tournament.
        </div>
      ) : (
        <div className="space-y-6">
          {/* Champion Banner */}
          <div data-testid="champion-model-banner" className="relative overflow-hidden border border-cyan-600/35 bg-[linear-gradient(110deg,rgba(255,255,255,0.98),rgba(236,254,255,0.85))] p-6 shadow-sm dark:border-cyan-400/50 dark:bg-[linear-gradient(110deg,rgba(15,23,42,0.95),rgba(6,18,32,0.9))] dark:shadow-[0_0_35px_rgba(0,242,254,0.08)]">
            <div className="flex flex-wrap items-center justify-between gap-4">
              <div className="flex items-center gap-4">
                <div className="grid h-12 w-12 place-items-center border border-cyan-600/40 bg-cyan-50 text-cyan-700 dark:border-cyan-400 dark:bg-cyan-400/20 dark:text-cyan-300 dark:shadow-[0_0_20px_#00f2fe]">
                  <Award size={24} />
                </div>
                <div>
                  <div className="flex items-center gap-2">
                    <span className="font-mono text-[10px] uppercase tracking-wider text-cyan-700 dark:text-cyan-300">Champion Model</span>
                    <Badge className="border-emerald-600/30 bg-emerald-50 text-[10px] text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-300">PRODUCTION CANDIDATE</Badge>
                  </div>
                  <h3 data-testid="champion-model-name" className="font-heading text-xl font-bold text-slate-900 dark:text-slate-50">{runData.best_model}</h3>
                  <div className="mt-1 flex flex-wrap gap-4 font-mono text-xs text-slate-600 dark:text-slate-400">
                    <span>Task: <strong className="text-slate-900 dark:text-slate-200">{runData.problem_type}</strong></span>
                    <span>•</span>
                    <span>Target: <strong className="text-cyan-700 dark:text-cyan-300">{runData.target_column}</strong></span>
                    <span>•</span>
                    <span>Trained in: <strong className="text-slate-900 dark:text-slate-200">{best?.training_time_ms}ms</strong></span>
                  </div>
                </div>
              </div>

              {best && (
                <div className="flex flex-wrap gap-3">
                  {Object.entries(best.metrics).slice(0, 4).map(([name, val]) => (
                    <div key={name} className="border border-slate-200 bg-white px-4 py-2 text-center dark:border-slate-800 dark:bg-slate-950/70">
                      <div className="font-mono text-[10px] uppercase text-slate-500 dark:text-slate-400">{name}</div>
                      <div className="font-heading text-lg font-bold text-cyan-700 dark:text-cyan-300">{val.toFixed(4)}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Model Leaderboard Table */}
          <div className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
            <div className="mb-4 flex items-center justify-between">
              <h3 data-testid="leaderboard-title" className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                <BrainCircuit size={16} className="text-cyan-700 dark:text-cyan-300" />
                Tournament Leaderboard ({runData.leaderboard.length} Algorithms Evaluated)
              </h3>
              <span className="font-mono text-xs text-slate-500">Sorted by primary validation score</span>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full text-left font-mono text-xs">
                <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-400">
                  <tr>
                    <th className="p-3">Rank</th>
                    <th className="p-3">Algorithm</th>
                    <th className="p-3">Problem Type</th>
                    <th className="p-3">Primary Metric</th>
                    <th className="p-3">Score</th>
                    <th className="p-3">Training Time</th>
                    <th className="p-3">Hyperparameters</th>
                    <th className="p-3 text-right">Action</th>
                  </tr>
                </thead>
                <tbody>
                  {runData.leaderboard.map((m, idx) => {
                    const isSelected = (selectedModel || runData.best_model) === m.model_name;
                    return (
                      <tr
                        key={m.model_name}
                        data-testid={`model-row-${idx}`}
                        className={`border-b border-slate-100 transition-colors dark:border-slate-800/40 ${
                          isSelected ? "bg-cyan-50/90 font-semibold dark:bg-cyan-950/30" : "hover:bg-slate-50 dark:hover:bg-slate-800/30"
                        }`}
                      >
                        <td className="p-3">
                          <span className={`inline-block px-1.5 py-0.5 rounded text-[10px] font-bold ${
                            idx === 0 ? "bg-cyan-600 text-white dark:bg-cyan-400 dark:text-slate-950" : "bg-slate-200 text-slate-700 dark:bg-slate-800 dark:text-slate-400"
                          }`}>
                            #{m.rank}
                          </span>
                        </td>
                        <td className="p-3 font-bold text-slate-900 dark:text-slate-200">{m.model_name}</td>
                        <td className="p-3 text-slate-600 dark:text-slate-400">{m.problem_type}</td>
                        <td className="p-3 text-slate-600 dark:text-slate-400">{m.primary_metric_name}</td>
                        <td className="p-3 font-bold text-cyan-700 dark:text-cyan-300">{m.primary_metric_value.toFixed(4)}</td>
                        <td className="p-3 text-slate-600 dark:text-slate-400">{m.training_time_ms.toFixed(1)}ms</td>
                        <td className="p-3 text-slate-500 text-[10px] max-w-xs truncate">
                          {JSON.stringify(m.hyperparameters).slice(0, 35)}...
                        </td>
                        <td className="p-3 text-right">
                          <Button
                            data-testid={`inspect-model-${idx}`}
                            onClick={() => setSelectedModel(m.model_name)}
                            variant="outline"
                            size="sm"
                            className="h-7 border-slate-300 bg-white text-[11px] text-slate-700 hover:border-cyan-600 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-300 dark:hover:border-cyan-400"
                          >
                            {isSelected ? "Selected" : "Inspect"}
                          </Button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {activeModel && (
              <div data-testid="inspected-model-panel" className="mt-4 border-t border-slate-200 pt-4 dark:border-slate-800">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div className="font-mono text-xs font-bold text-slate-900 dark:text-slate-100">
                    Inspected Candidate: <span className="text-cyan-700 dark:text-cyan-300">{activeModel.model_name}</span> (Rank #{activeModel.rank})
                  </div>
                  <div className="font-mono text-[11px] text-slate-500">
                    Training Runtime: {activeModel.training_time_ms.toFixed(1)}ms
                  </div>
                </div>
                <div className="grid gap-3 md:grid-cols-2">
                  <div className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                    <div className="mb-2 font-mono text-[10px] uppercase tracking-wider text-slate-500">Validation Metrics</div>
                    <div className="flex flex-wrap gap-3">
                      {Object.entries(activeModel.metrics).map(([k, v]) => (
                        <div key={k} className="font-mono text-xs">
                          <span className="text-slate-500 uppercase">{k}: </span>
                          <strong className="text-cyan-700 dark:text-cyan-300">{v.toFixed(4)}</strong>
                        </div>
                      ))}
                    </div>
                  </div>
                  <div className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60">
                    <div className="mb-2 font-mono text-[10px] uppercase tracking-wider text-slate-500">Hyperparameters</div>
                    <div className="flex flex-wrap gap-2">
                      {Object.entries(activeModel.hyperparameters).map(([k, v]) => (
                        <span key={k} className="border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-700 dark:border-slate-800 dark:bg-slate-900 dark:text-slate-300">
                          {k}={String(v)}
                        </span>
                      ))}
                    </div>
                  </div>
                </div>
              </div>
            )}
          </div>

          {/* Evaluation Visuals (Confusion Matrix, Actual vs Predicted, Feature Importance) */}
          <div className="grid gap-4 lg:grid-cols-2">
            {/* Feature Importance Bar */}
            <div data-testid="feature-importance-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
              <h3 className="mb-4 font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                <BarChart2 size={16} className="text-cyan-700 dark:text-cyan-300" />
                Model Feature Importance (Gini / TreeSHAP)
              </h3>
              {runData.feature_importance.length > 0 ? (
                <div className="h-60">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={runData.feature_importance} layout="vertical">
                      <CartesianGrid stroke={gridStroke} horizontal={false} />
                      <XAxis type="number" tick={{ fill: tickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <YAxis dataKey="feature" type="category" width={115} tick={{ fill: labelTickFill, fontSize: 10 }} axisLine={false} tickLine={false} />
                      <Tooltip {...tooltipProps} />
                      <Bar dataKey="importance" fill={primaryAccent} radius={[0, 2, 2, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <div className="p-6 text-center text-xs text-slate-500 font-mono">No tree feature importances found.</div>
              )}
            </div>

            {/* Actual vs Predicted OR Confusion Matrix */}
            <div data-testid="model-eval-visual-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
              {runData.evaluation_visuals.confusion_matrix ? (
                <div>
                  <h3 className="mb-4 font-heading text-base font-semibold text-slate-900 dark:text-slate-100">Validation Confusion Matrix</h3>
                  <div className="overflow-x-auto">
                    <table className="w-full text-center font-mono text-xs">
                      <thead>
                        <tr>
                          <th className="p-2 text-left text-slate-500">Actual \ Predicted</th>
                          {runData.evaluation_visuals.confusion_matrix.labels.map((l) => (
                            <th key={l} className="p-2 text-cyan-700 dark:text-cyan-300">{l}</th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {runData.evaluation_visuals.confusion_matrix.labels.map((l, r) => (
                          <tr key={l} className="border-t border-slate-200 dark:border-slate-800">
                            <td className="p-2 text-left font-bold text-slate-700 dark:text-slate-300">{l}</td>
                            {runData.evaluation_visuals.confusion_matrix?.matrix[r]?.map((val, c) => (
                              <td
                                key={c}
                                className={`p-3 font-bold ${
                                  r === c
                                    ? "bg-emerald-50 text-emerald-700 dark:bg-emerald-950/60 dark:text-emerald-300"
                                    : "bg-slate-50 text-slate-700 dark:bg-slate-950/60 dark:text-slate-300"
                                }`}
                              >
                                {val}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              ) : runData.evaluation_visuals.actual_vs_predicted ? (
                <div>
                  <h3 className="mb-4 font-heading text-base font-semibold text-slate-900 dark:text-slate-100">Actual vs. Predicted Fit</h3>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <ScatterChart>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="actual" name="Actual" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis dataKey="predicted" name="Predicted" tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Scatter data={runData.evaluation_visuals.actual_vs_predicted} fill={primaryAccent} />
                      </ScatterChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : runData.evaluation_visuals.elbow_curve ? (
                <div>
                  <h3 className="mb-4 font-heading text-base font-semibold text-slate-900 dark:text-slate-100">KMeans Inertia Elbow Curve</h3>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={runData.evaluation_visuals.elbow_curve}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="k" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Line type="monotone" dataKey="inertia" stroke={primaryAccent} strokeWidth={2} dot={true} />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              ) : (
                <div className="p-8 text-center text-xs text-slate-500 font-mono">Evaluation visuals ready.</div>
              )}
            </div>
          </div>

          {/* Adjustable Rows & Columns Prediction Table */}
          <div
            data-testid="automl-predictions-table-card"
            className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/55"
          >
            <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100">
                  Prediction Output Explorer
                </h3>
                <p className="font-mono text-[11px] text-slate-500">
                  Showing {visiblePredRows.length} of {totalPredRows} rows · {visiblePredCols.length} of {totalPredCols} feature columns
                  {predictionsData?.target_column ? ` · Target: ${predictionsData.target_column}` : ""}
                </p>
              </div>

              <div className="flex flex-wrap items-center gap-3 font-mono text-xs">
                <label className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                  <span>Rows:</span>
                  <input
                    data-testid="pred-rows-input"
                    type="number"
                    min={0}
                    max={Math.max(1, totalPredRows)}
                    value={predRowLimit}
                    onChange={(e) => setPredRowLimit(Math.max(0, Number(e.target.value) || 0))}
                    className="h-7 w-20 border border-slate-300 bg-white px-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                  <button
                    type="button"
                    onClick={() => setPredRowLimit(0)}
                    className={`border px-2 py-1 text-[10px] ${
                      predRowLimit === 0
                        ? "border-cyan-600 bg-cyan-50 text-cyan-700 dark:border-cyan-400 dark:bg-cyan-400/15 dark:text-cyan-300"
                        : "border-slate-300 text-slate-600 dark:border-slate-700 dark:text-slate-400"
                    }`}
                  >
                    All ({totalPredRows})
                  </button>
                </label>

                <label className="flex items-center gap-1.5 text-slate-600 dark:text-slate-300">
                  <span>Columns:</span>
                  <input
                    data-testid="pred-cols-input"
                    type="number"
                    min={0}
                    max={Math.max(1, totalPredCols)}
                    value={predColLimit}
                    onChange={(e) => setPredColLimit(Math.max(0, Number(e.target.value) || 0))}
                    className="h-7 w-20 border border-slate-300 bg-white px-2 text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                  <button
                    type="button"
                    onClick={() => setPredColLimit(0)}
                    className={`border px-2 py-1 text-[10px] ${
                      predColLimit === 0
                        ? "border-cyan-600 bg-cyan-50 text-cyan-700 dark:border-cyan-400 dark:bg-cyan-400/15 dark:text-cyan-300"
                        : "border-slate-300 text-slate-600 dark:border-slate-700 dark:text-slate-400"
                    }`}
                  >
                    All ({totalPredCols})
                  </button>
                </label>
              </div>
            </div>

            {loadingPredictions ? (
              <div className="p-6 text-center font-mono text-xs text-slate-500">Generating predictions...</div>
            ) : visiblePredRows.length > 0 ? (
              <div className="max-h-[420px] overflow-auto border border-slate-100 dark:border-slate-800/60">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="sticky top-0 z-10 border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-400">
                    <tr>
                      <th className="p-2.5 whitespace-nowrap">Row #</th>
                      <th className="p-2.5 whitespace-nowrap text-cyan-700 dark:text-cyan-300">Predicted</th>
                      <th className="p-2.5 whitespace-nowrap">Actual</th>
                      {visiblePredCols.map((col) => (
                        <th key={col} className="p-2.5 whitespace-nowrap">
                          {col}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {visiblePredRows.map((row) => (
                      <tr
                        key={row.row_index}
                        className="border-b border-slate-100 hover:bg-slate-50 dark:border-slate-800/40 dark:hover:bg-slate-800/30"
                      >
                        <td className="p-2.5 text-slate-400">{row.row_index}</td>
                        <td className="p-2.5 font-bold text-cyan-700 dark:text-cyan-300 whitespace-nowrap">
                          {String(row.predicted ?? "—")}
                        </td>
                        <td className="p-2.5 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                          {String(row.actual ?? "—")}
                        </td>
                        {visiblePredCols.map((col) => (
                          <td key={col} className="p-2.5 text-slate-600 dark:text-slate-400 whitespace-nowrap">
                            {String(row.features?.[col] ?? "—")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="p-6 text-center font-mono text-xs text-slate-500">
                No prediction rows available for this dataset.
              </div>
            )}
          </div>
        </div>
      )}
    </section>
  );
}

