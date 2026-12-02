import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import {
  Activity,
  AlertTriangle,
  Award,
  Cpu,
  Layers,
  Play,
  RefreshCw,
  RotateCcw,
  ShieldAlert,
  Sliders,
  Sparkles,
  TrendingDown,
} from "@/lib/lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "@/lib/recharts";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ApiError, apiGet, apiPost } from "@/lib/api";
import { getChartTheme } from "@/lib/chart-theme";
import { useTheme } from "@/lib/theme-context";
import type {
  DatasetProfile,
  TabularDLArchitecture,
  TabularDLPredictResponse,
  TabularDeepLearningResponse,
} from "@/types/analytics";

interface DeepLearningSectionProps {
  profile: DatasetProfile;
}

type DlTab = "loss" | "attributions" | "anomalies" | "simulator";
type CurveMode = "loss" | "score";

export function DeepLearningSection({ profile }: DeepLearningSectionProps) {
  const queryClient = useQueryClient();
  const { resolvedTheme } = useTheme();
  const isDark = resolvedTheme === "dark";
  const { palette, gridStroke, tickFill, labelTickFill, primaryAccent, secondaryAccent, negativeAccent, tooltipProps } =
    getChartTheme(isDark);

  const [activeTab, setActiveTab] = useState<DlTab>("loss");
  const [curveMode, setCurveMode] = useState<CurveMode>("loss");
  const [selectedArch, setSelectedArch] = useState<string>("TabularResNet");

  // Hyperparameters
  const [epochs, setEpochs] = useState<number>(35);
  const [hiddenDim, setHiddenDim] = useState<number>(64);
  const [learningRate, setLearningRate] = useState<number>(0.005);
  const [dropout, setDropout] = useState<number>(0.15);
  const [targetColumn, setTargetColumn] = useState<string>(profile.suggested_target || "");

  // What-If Neural Inference state
  const [simFeatures, setSimFeatures] = useState<Record<string, string | number>>({});
  const [simResult, setSimResult] = useState<TabularDLPredictResponse | null>(null);

  useEffect(() => {
    setTargetColumn(profile.suggested_target || "");
    setSimResult(null);
    setSelectedArch("TabularResNet");
  }, [profile.id, profile.suggested_target]);

  const { data: dlData, isLoading } = useQuery({
    queryKey: ["tabular-deep-learning", profile.id],
    queryFn: () =>
      apiGet<TabularDeepLearningResponse>(
        `/explainability/deep-learning?dataset_id=${encodeURIComponent(profile.id)}`
      ),
    enabled: Boolean(profile.id),
  });

  useEffect(() => {
    if (dlData?.default_sample) {
      setSimFeatures(dlData.default_sample);
    }
  }, [dlData?.dataset_id, dlData?.created_at, dlData?.default_sample]);

  const trainMutation = useMutation({
    mutationFn: () =>
      apiPost<TabularDeepLearningResponse>("/explainability/deep-learning/train", {
        dataset_id: profile.id,
        target_column: targetColumn || null,
        epochs,
        hidden_dim: hiddenDim,
        learning_rate: learningRate,
        dropout,
      }),
    onSuccess: (updated) => {
      queryClient.setQueryData(["tabular-deep-learning", profile.id], updated);
      setSimFeatures(updated.default_sample || {});
      setSimResult(null);
      toast.success("PyTorch Tabular Models Trained!", {
        description: `Best supervised net: ${updated.best_architecture} (${updated.hyperparameters.epochs} epochs)`,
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
            : "PyTorch training request failed.";
      toast.error("Tabular Deep Learning failed", { description: detail });
    },
  });

  const predictMutation = useMutation({
    mutationFn: (overrideFeatures?: Record<string, string | number>) =>
      apiPost<TabularDLPredictResponse>("/explainability/deep-learning/predict", {
        dataset_id: profile.id,
        features: overrideFeatures ?? simFeatures,
      }),
    onSuccess: (res) => {
      setSimResult(res);
      toast.success("Neural Inference Completed", {
        description: `ResNet: ${String(res.resnet_prediction)} · MLP: ${String(res.mlp_prediction)}`,
      });
    },
    onError: () => toast.error("Failed to execute PyTorch neural inference."),
  });

  const handleResetDefaults = () => {
    setEpochs(35);
    setHiddenDim(64);
    setLearningRate(0.005);
    setDropout(0.15);
    setTargetColumn(profile.suggested_target || "");
    toast.info("Hyperparameters reset to default PyTorch preset.");
  };

  const inspectedArch: TabularDLArchitecture | undefined = useMemo(() => {
    if (!dlData?.architecture_comparison?.length) return undefined;
    return (
      dlData.architecture_comparison.find((a) => a.architecture === selectedArch) ||
      dlData.architecture_comparison[0]
    );
  }, [dlData, selectedArch]);

  const targetCandidates = useMemo(
    () => profile.column_profiles.map((c) => c.name),
    [profile.column_profiles]
  );

  const loadAnomalyIntoSimulator = (rawValues: Record<string, string | number | boolean | null>) => {
    const merged: Record<string, string | number> = { ...(dlData?.default_sample || {}) };
    for (const field of dlData?.input_schema || []) {
      const candidate = rawValues[field.name];
      if (candidate !== undefined && candidate !== null) {
        merged[field.name] = typeof candidate === "boolean" ? String(candidate) : candidate;
      }
    }
    setSimFeatures(merged);
    setActiveTab("simulator");
    predictMutation.mutate(merged);
  };

  const successStroke = palette[3] || "#10b981";
  const warnStroke = palette[4] || "#f59e0b";

  return (
    <section id="deeplearning" data-testid="deeplearning-section" className="mt-14 scroll-mt-24">
      {/* Section Header */}
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            08 / PyTorch Tabular Deep Learning &amp; Autoencoder
          </div>
          <h2
            data-testid="deeplearning-title"
            className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50"
          >
            Tabular Neural Networks &amp; Autoencoder Anomaly Detection
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Train and benchmark real PyTorch{" "}
            <strong className="text-slate-800 dark:text-slate-200">TabularResNet</strong>,{" "}
            <strong className="text-slate-800 dark:text-slate-200">TabularMLP</strong>, and{" "}
            <strong className="text-slate-800 dark:text-slate-200">TabularAutoencoder</strong> on{" "}
            <strong className="text-cyan-700 dark:text-cyan-300">{profile.name}</strong> with epoch loss curves,
            input-gradient attributions, and reconstruction anomaly detection.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {dlData && (
            <Badge
              data-testid="dl-framework-badge"
              className="border-cyan-600/30 bg-cyan-50 px-2.5 py-1 font-mono text-[10px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300"
            >
              <Cpu size={12} className="mr-1.5" />
              {dlData.framework} · {dlData.problem_type}
            </Badge>
          )}
          <Button
            type="button"
            data-testid="dl-train-button"
            onClick={() => trainMutation.mutate()}
            disabled={trainMutation.isPending || isLoading}
            className="bg-cyan-600 font-bold text-white shadow-sm hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:shadow-[0_0_18px_rgba(0,242,254,0.2)] dark:hover:bg-cyan-300"
          >
            {trainMutation.isPending ? (
              <RefreshCw size={15} className="mr-2 animate-spin" />
            ) : (
              <Play size={15} className="mr-2" />
            )}
            {trainMutation.isPending ? "Training PyTorch Nets..." : "Train PyTorch Models"}
          </Button>
        </div>
      </div>

      {/* Hyperparameter Configuration Bar */}
      <div
        data-testid="dl-hyperparams-bar"
        className="mb-6 grid gap-3 border border-slate-200 bg-white p-4 shadow-2xs sm:grid-cols-2 lg:grid-cols-6 dark:border-slate-800 dark:bg-slate-900/60"
      >
        <div>
          <label
            htmlFor="dl-target-select"
            className="mb-1 flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400"
          >
            <Sparkles size={11} className="text-cyan-600 dark:text-cyan-400" />
            Target Column
          </label>
          <select
            id="dl-target-select"
            data-testid="dl-target-select"
            value={targetColumn}
            onChange={(e) => setTargetColumn(e.target.value)}
            className="h-8 w-full border border-slate-300 bg-slate-50 px-2 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:focus:border-cyan-400"
          >
            {targetCandidates.length === 0 && <option value="">Auto</option>}
            {targetCandidates.map((col) => (
              <option key={col} value={col}>
                {col}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <span className="flex items-center gap-1">
              <TrendingDown size={11} /> Epochs
            </span>
            <strong className="text-slate-900 dark:text-slate-100">{epochs}</strong>
          </div>
          <input
            type="range"
            data-testid="dl-epochs-slider"
            min={15}
            max={100}
            step={5}
            value={epochs}
            onChange={(e) => setEpochs(parseInt(e.target.value, 10))}
            className="mt-1.5 w-full accent-cyan-600 dark:accent-cyan-400"
          />
        </div>

        <div>
          <label
            htmlFor="dl-hidden-select"
            className="mb-1 flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400"
          >
            <Layers size={11} /> Hidden Width
          </label>
          <select
            id="dl-hidden-select"
            data-testid="dl-hidden-select"
            value={hiddenDim}
            onChange={(e) => setHiddenDim(parseInt(e.target.value, 10))}
            className="h-8 w-full border border-slate-300 bg-slate-50 px-2 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:focus:border-cyan-400"
          >
            {[32, 64, 128, 192].map((w) => (
              <option key={w} value={w}>
                {w} units
              </option>
            ))}
          </select>
        </div>

        <div>
          <label
            htmlFor="dl-lr-select"
            className="mb-1 flex items-center gap-1 font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400"
          >
            <Sliders size={11} /> Learning Rate
          </label>
          <select
            id="dl-lr-select"
            data-testid="dl-lr-select"
            value={learningRate}
            onChange={(e) => setLearningRate(parseFloat(e.target.value))}
            className="h-8 w-full border border-slate-300 bg-slate-50 px-2 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:focus:border-cyan-400"
          >
            {[0.001, 0.003, 0.005, 0.01, 0.02].map((lr) => (
              <option key={lr} value={lr}>
                {lr}
              </option>
            ))}
          </select>
        </div>

        <div>
          <div className="mb-1 flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
            <span>Dropout</span>
            <strong className="text-slate-900 dark:text-slate-100">{dropout.toFixed(2)}</strong>
          </div>
          <input
            type="range"
            data-testid="dl-dropout-slider"
            min={0.0}
            max={0.4}
            step={0.05}
            value={dropout}
            onChange={(e) => setDropout(parseFloat(e.target.value))}
            className="mt-1.5 w-full accent-cyan-600 dark:accent-cyan-400"
          />
        </div>

        <div className="flex items-end justify-end">
          <button
            type="button"
            data-testid="dl-reset-hyperparams-btn"
            onClick={handleResetDefaults}
            className="inline-flex h-8 w-full items-center justify-center gap-1.5 border border-slate-300 bg-slate-50 px-3 font-mono text-xs text-slate-700 transition-colors hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-300 dark:hover:bg-slate-800"
          >
            <RotateCcw size={12} />
            Reset Preset
          </button>
        </div>
      </div>

      {isLoading && !dlData ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Training PyTorch TabularMLP, TabularResNet &amp; TabularAutoencoder on {profile.name}...
        </div>
      ) : !dlData ? (
        <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
          Click &quot;Train PyTorch Models&quot; to evaluate neural architectures on the active dataset.
        </div>
      ) : (
        <div className="space-y-6">
          {/* 3 Architecture Scorecards */}
          <div data-testid="dl-architecture-cards" className="grid gap-4 lg:grid-cols-3">
            {dlData.architecture_comparison.map((arch) => {
              const isSelected = inspectedArch?.architecture === arch.architecture;
              const isAe = arch.architecture === "TabularAutoencoder";
              return (
                <button
                  key={arch.architecture}
                  type="button"
                  data-testid={`dl-arch-card-${arch.architecture}`}
                  onClick={() => setSelectedArch(arch.architecture)}
                  className={`text-left border p-5 shadow-2xs transition-colors ${
                    isSelected
                      ? "border-cyan-600 bg-cyan-50/50 dark:border-cyan-400 dark:bg-cyan-950/25"
                      : "border-slate-200 bg-white hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900/60 dark:hover:border-slate-700"
                  }`}
                >
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="font-heading text-base font-bold text-slate-900 dark:text-slate-50">
                      {arch.architecture}
                    </span>
                    {arch.is_best_supervised ? (
                      <Badge className="border-emerald-600/30 bg-emerald-50 font-mono text-[9px] text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-950/40 dark:text-emerald-300">
                        <Award size={10} className="mr-1" />
                        TOP SUPERVISED
                      </Badge>
                    ) : isAe ? (
                      <Badge className="border-indigo-600/30 bg-indigo-50 font-mono text-[9px] text-indigo-700 dark:border-indigo-400/30 dark:bg-indigo-950/40 dark:text-indigo-300">
                        ANOMALY DETECTOR
                      </Badge>
                    ) : (
                      <Badge className="border-slate-300 bg-slate-100 font-mono text-[9px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                        BASELINE NET
                      </Badge>
                    )}
                  </div>

                  <div className="mt-1 font-mono text-[11px] text-slate-500 dark:text-slate-400">
                    {arch.paradigm}
                  </div>

                  <div className="mt-4 flex items-baseline justify-between border-t border-slate-200 pt-3 dark:border-slate-800">
                    <div>
                      <div className="font-mono text-[10px] uppercase text-slate-500">
                        {arch.primary_metric_name}
                      </div>
                      <div className="font-heading text-2xl font-extrabold text-cyan-700 dark:text-cyan-300">
                        {arch.primary_metric_value.toFixed(4)}
                      </div>
                    </div>
                    <div className="text-right font-mono text-[11px] text-slate-600 dark:text-slate-400">
                      <div>{arch.parameters.toLocaleString()} params</div>
                      <div>{arch.training_time_ms.toFixed(1)} ms</div>
                    </div>
                  </div>

                  <div className="mt-3 grid grid-cols-2 gap-1.5 font-mono text-[10px]">
                    {Object.entries(arch.metrics).map(([k, v]) => (
                      <div
                        key={k}
                        className="flex justify-between border border-slate-200/80 bg-slate-50 px-2 py-1 dark:border-slate-800 dark:bg-slate-950/60"
                      >
                        <span className="truncate text-slate-500">{k}</span>
                        <strong className="ml-1 text-slate-900 dark:text-slate-200">{v}</strong>
                      </div>
                    ))}
                  </div>
                </button>
              );
            })}
          </div>

          {/* Interactive View Switcher */}
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex flex-wrap gap-1.5 border border-slate-200 bg-slate-100 p-1 dark:border-slate-800 dark:bg-slate-950">
              {[
                { id: "loss", label: "Loss & Score Curves" },
                { id: "attributions", label: "Gradient Attributions" },
                { id: "anomalies", label: `Autoencoder Anomalies (${dlData.anomaly_detection.flagged_count})` },
                { id: "simulator", label: "Neural What-If Simulator" },
              ].map((tab) => {
                const active = activeTab === tab.id;
                return (
                  <button
                    key={tab.id}
                    type="button"
                    data-testid={`dl-tab-${tab.id}`}
                    onClick={() => setActiveTab(tab.id as DlTab)}
                    className={`px-3 py-1.5 font-mono text-xs transition-colors ${
                      active
                        ? "bg-cyan-600 font-bold text-white dark:bg-cyan-400 dark:text-slate-950"
                        : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                    }`}
                  >
                    {tab.label}
                  </button>
                );
              })}
            </div>

            <div className="font-mono text-[11px] text-slate-500 dark:text-slate-400">
              Train: <strong className="text-slate-800 dark:text-slate-200">{dlData.train_samples}</strong> rows · Val:{" "}
              <strong className="text-slate-800 dark:text-slate-200">{dlData.val_samples}</strong> rows · Encoded dims:{" "}
              <strong className="text-cyan-700 dark:text-cyan-300">{dlData.num_features}</strong>
            </div>
          </div>

          {/* TAB 1: LOSS CURVES + MODULE ARCHITECTURE */}
          {activeTab === "loss" && (
            <div className="grid gap-6 lg:grid-cols-[1.55fr_1fr]">
              <div
                data-testid="dl-loss-curves-card"
                className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60"
              >
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
                  <div>
                    <h3 className="flex items-center gap-2 font-heading text-base font-bold text-slate-900 dark:text-slate-100">
                      <Activity size={16} className="text-cyan-700 dark:text-cyan-300" />
                      {curveMode === "loss"
                        ? "Multi-Architecture Training & Validation Loss Curves"
                        : "Validation Metric Progression (TabularResNet vs TabularMLP)"}
                    </h3>
                    <p className="font-mono text-xs text-slate-500 dark:text-slate-400">
                      Optimizer: {dlData.hyperparameters.optimizer} · LR: {dlData.hyperparameters.learning_rate} · Scheduler:{" "}
                      {dlData.hyperparameters.scheduler}
                    </p>
                  </div>

                  <div className="flex gap-1 border border-slate-200 bg-slate-100 p-0.5 dark:border-slate-800 dark:bg-slate-950">
                    <button
                      type="button"
                      data-testid="dl-curve-mode-loss"
                      onClick={() => setCurveMode("loss")}
                      className={`px-2.5 py-1 font-mono text-[10px] transition-colors ${
                        curveMode === "loss"
                          ? "bg-white font-bold text-cyan-700 shadow-2xs dark:bg-slate-800 dark:text-cyan-300"
                          : "text-slate-600 dark:text-slate-400"
                      }`}
                    >
                      Loss Curves
                    </button>
                    <button
                      type="button"
                      data-testid="dl-curve-mode-score"
                      onClick={() => setCurveMode("score")}
                      className={`px-2.5 py-1 font-mono text-[10px] transition-colors ${
                        curveMode === "score"
                          ? "bg-white font-bold text-cyan-700 shadow-2xs dark:bg-slate-800 dark:text-cyan-300"
                          : "text-slate-600 dark:text-slate-400"
                      }`}
                    >
                      Val Score
                    </button>
                  </div>
                </div>

                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    {curveMode === "loss" ? (
                      <LineChart data={dlData.loss_curves}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis
                          dataKey="epoch"
                          tick={{ fill: tickFill, fontSize: 10 }}
                          label={{ value: "Epoch", position: "insideBottomRight", offset: -4, fill: tickFill, fontSize: 10 }}
                        />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Line
                          type="monotone"
                          dataKey="resnet_val_loss"
                          name="ResNet Val Loss"
                          stroke={primaryAccent}
                          strokeWidth={2.4}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="resnet_train_loss"
                          name="ResNet Train Loss"
                          stroke={primaryAccent}
                          strokeWidth={1.5}
                          strokeDasharray="4 4"
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="mlp_val_loss"
                          name="MLP Val Loss"
                          stroke={secondaryAccent}
                          strokeWidth={2.2}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="ae_val_loss"
                          name="Autoencoder Val MSE"
                          stroke={successStroke}
                          strokeWidth={2.0}
                          dot={false}
                        />
                      </LineChart>
                    ) : (
                      <LineChart data={dlData.loss_curves}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="epoch" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} domain={["auto", "auto"]} />
                        <Tooltip {...tooltipProps} />
                        <Legend wrapperStyle={{ fontSize: 11 }} />
                        <Line
                          type="monotone"
                          dataKey="resnet_val_score"
                          name={`TabularResNet (${dlData.problem_type === "Classification" ? "F1" : "R2"})`}
                          stroke={primaryAccent}
                          strokeWidth={2.4}
                          dot={false}
                        />
                        <Line
                          type="monotone"
                          dataKey="mlp_val_score"
                          name={`TabularMLP (${dlData.problem_type === "Classification" ? "F1" : "R2"})`}
                          stroke={secondaryAccent}
                          strokeWidth={2.2}
                          dot={false}
                        />
                      </LineChart>
                    )}
                  </ResponsiveContainer>
                </div>
              </div>

              {/* PyTorch Layer Structure Inspector */}
              <div
                data-testid="dl-layer-inspector-card"
                className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60"
              >
                <div className="mb-3 flex items-center justify-between border-b border-slate-200 pb-3 dark:border-slate-800">
                  <div>
                    <h3 className="flex items-center gap-2 font-heading text-base font-bold text-slate-900 dark:text-slate-100">
                      <Layers size={16} className="text-indigo-600 dark:text-indigo-300" />
                      PyTorch Layer Graph
                    </h3>
                    <p className="font-mono text-[11px] text-cyan-700 dark:text-cyan-300">
                      {inspectedArch?.display_name}
                    </p>
                  </div>
                  <Badge className="border-slate-300 bg-slate-100 font-mono text-[10px] text-slate-700 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-300">
                    {inspectedArch?.parameters.toLocaleString()} params
                  </Badge>
                </div>

                <div className="space-y-2">
                  {(inspectedArch?.layers || []).map((lyr, idx) => (
                    <div
                      key={`${lyr.layer}-${idx}`}
                      className="flex items-center justify-between border border-slate-200 bg-slate-50 px-3 py-2 font-mono text-xs dark:border-slate-800 dark:bg-slate-950/60"
                    >
                      <div className="min-w-0">
                        <div className="truncate font-bold text-slate-900 dark:text-slate-200">
                          {lyr.layer}
                        </div>
                        <div className="text-[10px] text-slate-500">
                          {lyr.layer_type} · {lyr.shape}
                        </div>
                      </div>
                      <span className="ml-2 shrink-0 text-[11px] font-bold text-cyan-700 dark:text-cyan-300">
                        {lyr.params.toLocaleString()}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            </div>
          )}

          {/* TAB 2: INPUT-GRADIENT FEATURE ATTRIBUTIONS */}
          {activeTab === "attributions" && (
            <div
              data-testid="dl-attributions-card"
              className="grid gap-6 border border-slate-200 bg-white p-6 shadow-2xs lg:grid-cols-[1.35fr_1fr] dark:border-slate-800 dark:bg-slate-900/60"
            >
              <div>
                <h3 className="mb-1 flex items-center gap-2 font-heading text-base font-bold text-slate-900 dark:text-slate-100">
                  <Sparkles size={16} className="text-cyan-700 dark:text-cyan-300" />
                  PyTorch Input×Gradient Feature Saliency (%)
                </h3>
                <p className="mb-4 font-mono text-xs text-slate-500 dark:text-slate-400">
                  Exact autograd sensitivity comparing how strongly TabularResNet and TabularMLP rely on each input feature.
                </p>

                <div className="h-72">
                  <ResponsiveContainer width="100%" height="100%">
                    <BarChart data={dlData.feature_attributions} layout="vertical" margin={{ left: 10, right: 16 }}>
                      <CartesianGrid stroke={gridStroke} horizontal={false} />
                      <XAxis type="number" tick={{ fill: tickFill, fontSize: 10 }} unit="%" />
                      <YAxis
                        dataKey="feature"
                        type="category"
                        width={125}
                        tick={{ fill: labelTickFill, fontSize: 10 }}
                      />
                      <Tooltip {...tooltipProps} />
                      <Legend wrapperStyle={{ fontSize: 11 }} />
                      <Bar dataKey="resnet_importance" name="TabularResNet %" fill={primaryAccent} radius={[0, 2, 2, 0]} />
                      <Bar dataKey="mlp_importance" name="TabularMLP %" fill={secondaryAccent} radius={[0, 2, 2, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                </div>
              </div>

              <div>
                <h4 className="mb-3 font-mono text-xs uppercase tracking-wider text-slate-600 dark:text-slate-400">
                  Neural Attribution &amp; Autoencoder Recon Share
                </h4>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-400">
                      <tr>
                        <th className="p-2.5">Feature</th>
                        <th className="p-2.5 text-right">ResNet</th>
                        <th className="p-2.5 text-right">MLP</th>
                        <th className="p-2.5 text-right">AE Error</th>
                      </tr>
                    </thead>
                    <tbody>
                      {dlData.feature_attributions.map((row) => (
                        <tr
                          key={row.feature}
                          className="border-b border-slate-100 dark:border-slate-800/50"
                        >
                          <td className="p-2.5 font-bold text-slate-900 dark:text-slate-200">{row.feature}</td>
                          <td className="p-2.5 text-right text-cyan-700 dark:text-cyan-300">
                            {row.resnet_importance.toFixed(1)}%
                          </td>
                          <td className="p-2.5 text-right text-indigo-600 dark:text-indigo-300">
                            {row.mlp_importance.toFixed(1)}%
                          </td>
                          <td className="p-2.5 text-right text-emerald-600 dark:text-emerald-400">
                            {row.autoencoder_recon_share.toFixed(1)}%
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* TAB 3: AUTOENCODER ANOMALY DETECTION */}
          {activeTab === "anomalies" && (
            <div data-testid="dl-anomalies-card" className="space-y-6">
              {/* 4 Anomaly KPIs */}
              <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
                <div className="border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Flagged Anomalies</div>
                  <div className="mt-1 flex items-center gap-2 font-heading text-2xl font-extrabold text-pink-600 dark:text-pink-400">
                    <AlertTriangle size={18} />
                    {dlData.anomaly_detection.flagged_count} / {dlData.anomaly_detection.total_evaluated}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-500">
                    {dlData.anomaly_detection.anomaly_rate_pct}% outside 95th percentile
                  </div>
                </div>
                <div className="border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Anomaly Threshold (MSE)</div>
                  <div className="mt-1 font-heading text-2xl font-extrabold text-amber-600 dark:text-amber-300">
                    {dlData.anomaly_detection.threshold}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-500">
                    Latent bottleneck: {dlData.anomaly_detection.latent_dim}D
                  </div>
                </div>
                <div className="border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Normal vs Anomaly MSE</div>
                  <div className="mt-1 font-heading text-2xl font-extrabold text-cyan-700 dark:text-cyan-300">
                    {dlData.anomaly_detection.mean_normal_mse} → {dlData.anomaly_detection.mean_anomaly_mse}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-500">Reconstruction separation</div>
                </div>
                <div className="border border-slate-200 bg-white p-4 dark:border-slate-800 dark:bg-slate-900/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Autoencoder Recon R2</div>
                  <div className="mt-1 font-heading text-2xl font-extrabold text-emerald-600 dark:text-emerald-400">
                    {dlData.anomaly_detection.recon_r2}
                  </div>
                  <div className="mt-1 font-mono text-[11px] text-slate-500">Manifold variance captured</div>
                </div>
              </div>

              <div className="grid gap-6 lg:grid-cols-2">
                <div className="border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900/60">
                  <h4 className="mb-3 flex items-center gap-2 font-heading text-sm font-bold text-slate-900 dark:text-slate-100">
                    <ShieldAlert size={15} className="text-pink-600 dark:text-pink-400" />
                    Sorted Reconstruction Error Curve vs Threshold
                  </h4>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <AreaChart data={dlData.anomaly_detection.error_curve}>
                        <CartesianGrid stroke={gridStroke} />
                        <XAxis dataKey="rank_pct" unit="%" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis tick={{ fill: tickFill, fontSize: 10 }} />
                        <Tooltip {...tooltipProps} />
                        <ReferenceLine
                          y={dlData.anomaly_detection.threshold}
                          stroke={negativeAccent}
                          strokeDasharray="4 4"
                          label={{ value: "95% Threshold", fill: negativeAccent, fontSize: 10 }}
                        />
                        <Area
                          type="monotone"
                          dataKey="recon_error"
                          name="Reconstruction MSE"
                          stroke={primaryAccent}
                          fill={primaryAccent}
                          fillOpacity={0.22}
                        />
                      </AreaChart>
                    </ResponsiveContainer>
                  </div>
                </div>

                <div className="border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900/60">
                  <h4 className="mb-3 font-heading text-sm font-bold text-slate-900 dark:text-slate-100">
                    Per-Feature Reconstruction Error (Normal vs Anomaly)
                  </h4>
                  <div className="h-60">
                    <ResponsiveContainer width="100%" height="100%">
                      <BarChart
                        data={dlData.anomaly_detection.feature_reconstruction_errors}
                        layout="vertical"
                        margin={{ left: 10, right: 14 }}
                      >
                        <CartesianGrid stroke={gridStroke} horizontal={false} />
                        <XAxis type="number" tick={{ fill: tickFill, fontSize: 10 }} />
                        <YAxis
                          dataKey="feature"
                          type="category"
                          width={110}
                          tick={{ fill: labelTickFill, fontSize: 10 }}
                        />
                        <Tooltip {...tooltipProps} />
                        <Legend wrapperStyle={{ fontSize: 10 }} />
                        <Bar dataKey="normal_mse" name="Normal MSE" fill={successStroke} />
                        <Bar dataKey="anomaly_mse" name="Anomaly MSE" fill={warnStroke} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                </div>
              </div>

              {/* Top Flagged Records Table */}
              <div className="border border-slate-200 bg-white p-5 dark:border-slate-800 dark:bg-slate-900/60">
                <h4 className="mb-3 font-heading text-sm font-bold text-slate-900 dark:text-slate-100">
                  Top High-Reconstruction-Error Records
                </h4>
                <div className="overflow-x-auto">
                  <table className="w-full text-left font-mono text-xs">
                    <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-400">
                      <tr>
                        <th className="p-2.5">Row #</th>
                        <th className="p-2.5">Recon MSE</th>
                        <th className="p-2.5">Z-Score</th>
                        <th className="p-2.5">Status</th>
                        <th className="p-2.5">Top Driver</th>
                        <th className="p-2.5">Snapshot</th>
                        <th className="p-2.5 text-right">Simulator</th>
                      </tr>
                    </thead>
                    <tbody>
                      {dlData.anomaly_detection.top_anomalies.map((rec) => (
                        <tr
                          key={rec.row_index}
                          className="border-b border-slate-100 dark:border-slate-800/50"
                        >
                          <td className="p-2.5 font-bold text-slate-900 dark:text-slate-100">#{rec.row_index}</td>
                          <td className="p-2.5 font-bold text-cyan-700 dark:text-cyan-300">{rec.recon_error}</td>
                          <td className="p-2.5 text-slate-600 dark:text-slate-400">{rec.z_score}σ</td>
                          <td className="p-2.5">
                            <Badge
                              className={`text-[9px] ${
                                rec.is_anomaly
                                  ? "border-pink-600/30 bg-pink-50 text-pink-700 dark:border-pink-400/30 dark:bg-pink-950/40 dark:text-pink-300"
                                  : "border-emerald-600/30 bg-emerald-50 text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-950/40 dark:text-emerald-300"
                              }`}
                            >
                              {rec.is_anomaly ? "ANOMALY" : "BORDERLINE"}
                            </Badge>
                          </td>
                          <td className="p-2.5 text-indigo-600 dark:text-indigo-300">{rec.top_driver_feature}</td>
                          <td className="max-w-xs truncate p-2.5 text-[10px] text-slate-500">
                            {Object.entries(rec.raw_values)
                              .slice(0, 4)
                              .map(([k, v]) => `${k}=${v}`)
                              .join(" · ")}
                          </td>
                          <td className="p-2.5 text-right">
                            <Button
                              type="button"
                              size="sm"
                              variant="outline"
                              data-testid={`dl-load-anomaly-${rec.row_index}`}
                              onClick={() => loadAnomalyIntoSimulator(rec.raw_values)}
                              className="h-7 border-slate-300 bg-white text-[10px] dark:border-slate-700 dark:bg-slate-950"
                            >
                              Test Row
                            </Button>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              </div>
            </div>
          )}

          {/* TAB 4: NEURAL WHAT-IF INFERENCE SIMULATOR */}
          {activeTab === "simulator" && (
            <div
              data-testid="dl-simulator-card"
              className="grid gap-6 border border-slate-200 bg-white p-6 shadow-2xs lg:grid-cols-[1.25fr_1fr] dark:border-slate-800 dark:bg-slate-900/60"
            >
              <div>
                <div className="mb-4 flex flex-wrap items-center justify-between gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
                  <div>
                    <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100">
                      Interactive What-If Neural Inference
                    </h3>
                    <p className="font-mono text-xs text-slate-500 dark:text-slate-400">
                      Adjust feature inputs to compare live PyTorch TabularResNet, TabularMLP, and Autoencoder outputs.
                    </p>
                  </div>
                  <Button
                    type="button"
                    size="sm"
                    variant="outline"
                    data-testid="dl-sim-reset-btn"
                    onClick={() => {
                      setSimFeatures(dlData.default_sample || {});
                      setSimResult(null);
                    }}
                    className="h-7 font-mono text-[11px]"
                  >
                    Median Baseline
                  </Button>
                </div>

                <div className="grid gap-3 sm:grid-cols-2">
                  {dlData.input_schema.map((field) => (
                    <div
                      key={field.name}
                      className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-950/60"
                    >
                      <label
                        htmlFor={`sim-field-${field.name}`}
                        className="mb-1 block font-mono text-[10px] font-bold uppercase text-slate-600 dark:text-slate-400"
                      >
                        {field.name}
                      </label>
                      {field.dtype === "categorical" && field.options ? (
                        <select
                          id={`sim-field-${field.name}`}
                          data-testid={`dl-sim-input-${field.name}`}
                          value={String(simFeatures[field.name] ?? field.default_value)}
                          onChange={(e) =>
                            setSimFeatures((prev) => ({ ...prev, [field.name]: e.target.value }))
                          }
                          className="h-8 w-full border border-slate-300 bg-white px-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                        >
                          {field.options.map((opt) => (
                            <option key={opt} value={opt}>
                              {opt}
                            </option>
                          ))}
                        </select>
                      ) : (
                        <div className="space-y-1">
                          <input
                            id={`sim-field-${field.name}`}
                            data-testid={`dl-sim-input-${field.name}`}
                            type="number"
                            step="any"
                            value={simFeatures[field.name] ?? field.default_value}
                            onChange={(e) =>
                              setSimFeatures((prev) => ({
                                ...prev,
                                [field.name]: e.target.value === "" ? "" : Number(e.target.value),
                              }))
                            }
                            className="h-8 w-full border border-slate-300 bg-white px-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200"
                          />
                          {field.min_val !== undefined && field.max_val !== undefined && (
                            <div className="font-mono text-[10px] text-slate-500">
                              Range: [{field.min_val} .. {field.max_val}]
                            </div>
                          )}
                        </div>
                      )}
                    </div>
                  ))}
                </div>

                <Button
                  type="button"
                  data-testid="dl-run-predict-btn"
                  onClick={() => predictMutation.mutate(undefined)}
                  disabled={predictMutation.isPending}
                  className="mt-4 w-full bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
                >
                  {predictMutation.isPending ? "Running Forward Pass..." : "Run PyTorch Neural Prediction"}
                </Button>
              </div>

              {/* Inference Results Panel */}
              <div className="flex flex-col justify-between border border-slate-200 bg-slate-50 p-5 dark:border-slate-800 dark:bg-slate-950/60">
                <div>
                  <h4 className="font-mono text-xs uppercase tracking-wider text-cyan-700 dark:text-cyan-300">
                    Multi-Architecture Forward Pass Output
                  </h4>
                  <p className="mt-1 font-mono text-[11px] text-slate-500">
                    Target: <strong>{dlData.target_column}</strong> ({dlData.problem_type})
                  </p>

                  {simResult ? (
                    <div data-testid="dl-predict-results" className="mt-5 space-y-3">
                      <div className="border border-cyan-600/30 bg-white p-3.5 dark:border-cyan-400/30 dark:bg-slate-900">
                        <div className="font-mono text-[10px] uppercase text-slate-500">
                          TabularResNet Prediction
                        </div>
                        <div className="mt-1 flex items-baseline justify-between">
                          <span className="font-heading text-2xl font-extrabold text-cyan-700 dark:text-cyan-300">
                            {String(simResult.resnet_prediction)}
                          </span>
                          {simResult.resnet_confidence_pct !== null && (
                            <span className="font-mono text-xs font-bold text-emerald-600 dark:text-emerald-400">
                              {simResult.resnet_confidence_pct}% conf
                            </span>
                          )}
                        </div>
                      </div>

                      <div className="border border-indigo-600/30 bg-white p-3.5 dark:border-indigo-400/30 dark:bg-slate-900">
                        <div className="font-mono text-[10px] uppercase text-slate-500">
                          TabularMLP Prediction
                        </div>
                        <div className="mt-1 flex items-baseline justify-between">
                          <span className="font-heading text-2xl font-extrabold text-indigo-700 dark:text-indigo-300">
                            {String(simResult.mlp_prediction)}
                          </span>
                          {simResult.mlp_confidence_pct !== null && (
                            <span className="font-mono text-xs font-bold text-emerald-600 dark:text-emerald-400">
                              {simResult.mlp_confidence_pct}% conf
                            </span>
                          )}
                        </div>
                      </div>

                      <div
                        className={`border p-3.5 ${
                          simResult.is_anomaly
                            ? "border-pink-500/40 bg-pink-50 dark:bg-pink-950/25"
                            : "border-emerald-500/40 bg-emerald-50 dark:bg-emerald-950/25"
                        }`}
                      >
                        <div className="flex items-center justify-between font-mono text-[10px] uppercase">
                          <span className="text-slate-600 dark:text-slate-300">Autoencoder Anomaly Check</span>
                          <Badge
                            className={
                              simResult.is_anomaly
                                ? "bg-pink-600 text-white"
                                : "bg-emerald-600 text-white"
                            }
                          >
                            {simResult.is_anomaly ? "ANOMALY FLAGGED" : "IN-DISTRIBUTION"}
                          </Badge>
                        </div>
                        <div className="mt-2 font-mono text-xs text-slate-800 dark:text-slate-200">
                          Recon MSE: <strong>{simResult.autoencoder_recon_error}</strong> (Threshold:{" "}
                          {simResult.anomaly_threshold})
                        </div>
                        <div className="mt-1 font-mono text-[11px] text-slate-600 dark:text-slate-400">
                          Primary Reconstruction Driver: <strong>{simResult.top_reconstruction_driver}</strong>
                        </div>
                      </div>
                    </div>
                  ) : (
                    <div className="mt-8 border border-dashed border-slate-300 p-6 text-center font-mono text-xs text-slate-500 dark:border-slate-700">
                      Adjust input values on the left and click &quot;Run PyTorch Neural Prediction&quot; to inspect
                      TabularResNet, TabularMLP, and Autoencoder anomaly scores.
                    </div>
                  )}
                </div>
              </div>
            </div>
          )}
        </div>
      )}
    </section>
  );
}
