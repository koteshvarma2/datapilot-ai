import { useEffect, useState } from "react";
import { Check, RefreshCw, Sparkles, Wand2 } from "@/lib/lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { apiPost } from "@/lib/api";
import type { CleanOptions, CleanResult, DatasetProfile } from "@/types/analytics";

interface DataCleaningSectionProps {
  profile: DatasetProfile;
  onCleanApplied: (updatedProfile?: DatasetProfile | null) => void;
}

export function DataCleaningSection({ profile, onCleanApplied }: DataCleaningSectionProps) {
  const [missingMethod, setMissingMethod] = useState("median");
  const [outlierMethod, setOutlierMethod] = useState("iqr");
  const [removeDuplicates, setRemoveDuplicates] = useState(true);
  const [scalingMethod, setScalingMethod] = useState("standard");
  const [encodingMethod, setEncodingMethod] = useState("onehot");
  const [isCleaning, setIsCleaning] = useState(false);
  const [cleanResult, setCleanResult] = useState<CleanResult | null>(null);

  useEffect(() => {
    if (!profile.source.includes("DataPilot Cleaner")) {
      setCleanResult(null);
    }
  }, [profile.id, profile.source]);

  const runCleaning = async () => {
    setIsCleaning(true);
    const options: CleanOptions = {
      missing_method: missingMethod,
      outlier_method: outlierMethod,
      remove_duplicates: removeDuplicates,
      scaling_method: scalingMethod,
      encoding_method: encodingMethod,
      target_column: profile.suggested_target,
    };

    try {
      const res = await apiPost<CleanResult>("/clean/", {
        dataset_id: profile.id,
        options,
      });
      setCleanResult(res);
      toast.success("Data Cleansed & Imputed!", {
        description: `${res.missing_imputed} nulls imputed, ${res.outliers_treated} outliers treated, ${res.features_created} features engineered.`,
      });
      onCleanApplied(res.updated_profile ?? null);
    } catch {
      toast.error("Data cleaning encountered an error.");
    } finally {
      setIsCleaning(false);
    }
  };

  return (
    <section id="cleaning" data-testid="cleaning-section" className="mt-14 scroll-mt-24">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            03 / Automated Preprocessing &amp; Cleaning
          </div>
          <h2 data-testid="cleaning-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Intelligent Data Cleanser &amp; Feature Transformer
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Handle missing values, isolate outliers, normalize distributions, and encode categoricals for production ML.
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            data-testid="toggle-dedupe-button"
            onClick={() => setRemoveDuplicates((v) => !v)}
            className={`flex items-center gap-2 border px-3 py-2 font-mono text-xs transition-colors ${
              removeDuplicates
                ? "border-emerald-600/40 bg-emerald-50 text-emerald-800 dark:border-emerald-400/40 dark:bg-emerald-400/10 dark:text-emerald-300"
                : "border-slate-300 bg-white text-slate-600 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-400"
            }`}
          >
            <Check size={13} className={removeDuplicates ? "opacity-100" : "opacity-30"} />
            <span>Deduplicate Rows ({profile.duplicate_rows})</span>
          </button>

          <Button
            data-testid="run-cleaning-button"
            onClick={runCleaning}
            disabled={isCleaning}
            className="bg-cyan-600 font-bold text-white hover:bg-cyan-700 shadow-sm dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300 dark:shadow-[0_0_18px_rgba(0,242,254,0.2)]"
          >
            {isCleaning ? <RefreshCw size={15} className="mr-2 animate-spin" /> : <Wand2 size={15} className="mr-2" />}
            {isCleaning ? "Executing Cleaning Pipeline..." : "Execute Cleaning Pipeline"}
          </Button>
        </div>
      </div>

      <div className="grid gap-4 lg:grid-cols-4">
        {/* Missing Values Card */}
        <div data-testid="missing-handler-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-3 flex items-center justify-between">
            <span className="font-mono text-xs uppercase tracking-wider text-cyan-700 dark:text-cyan-300">Missing Values</span>
            <Badge className="border-slate-200 bg-slate-100 text-[10px] text-amber-700 dark:border-slate-700 dark:bg-slate-800 dark:text-amber-300">
              {profile.missing_cells.toLocaleString()} cells flagged
            </Badge>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">Choose imputation strategy:</p>
          <div className="mt-3 space-y-1.5">
            {[
              { id: "median", label: "Median Imputation", desc: "Robust against skew" },
              { id: "mean", label: "Mean Imputation", desc: "Standard continuous average" },
              { id: "mode", label: "Mode Imputation", desc: "Most frequent category" },
              { id: "knn", label: "KNN Imputer", desc: "Multi-variate nearest neighbor" },
              { id: "drop", label: "Drop Incomplete Rows", desc: "Purge records with nulls" },
            ].map((opt) => (
              <button
                key={opt.id}
                data-testid={`missing-opt-${opt.id}`}
                onClick={() => setMissingMethod(opt.id)}
                className={`flex w-full items-center justify-between border px-3 py-2 text-left text-xs transition-colors ${
                  missingMethod === opt.id
                    ? "border-cyan-600 bg-cyan-50 text-cyan-900 dark:border-cyan-400 dark:bg-cyan-400/10 dark:text-cyan-200"
                    : "border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400 dark:hover:border-slate-700 dark:hover:text-slate-200"
                }`}
              >
                <div>
                  <div className="font-semibold">{opt.label}</div>
                  <div className="text-[10px] text-slate-500">{opt.desc}</div>
                </div>
                {missingMethod === opt.id && <Check size={14} className="text-cyan-700 dark:text-cyan-300" />}
              </button>
            ))}
          </div>
        </div>

        {/* Outlier Handler Card */}
        <div data-testid="outlier-handler-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-3 flex items-center justify-between">
            <span className="font-mono text-xs uppercase tracking-wider text-cyan-700 dark:text-cyan-300">Outlier Treatment</span>
            <Badge className="border-slate-200 bg-slate-100 text-[10px] text-pink-700 dark:border-slate-700 dark:bg-slate-800 dark:text-pink-300">
              {profile.anomaly_count.toLocaleString()} anomalies
            </Badge>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">Identify &amp; mitigate extreme values:</p>
          <div className="mt-3 space-y-1.5">
            {[
              { id: "iqr", label: "IQR 1.5x Clipping", desc: "Tukey interquartile boundary" },
              { id: "zscore", label: "Z-Score (3-Sigma)", desc: "Standard normal threshold" },
              { id: "isolation_forest", label: "Isolation Forest", desc: "Ensemble tree isolation" },
              { id: "none", label: "No Outlier Treatment", desc: "Preserve raw values" },
            ].map((opt) => (
              <button
                key={opt.id}
                data-testid={`outlier-opt-${opt.id}`}
                onClick={() => setOutlierMethod(opt.id)}
                className={`flex w-full items-center justify-between border px-3 py-2 text-left text-xs transition-colors ${
                  outlierMethod === opt.id
                    ? "border-cyan-600 bg-cyan-50 text-cyan-900 dark:border-cyan-400 dark:bg-cyan-400/10 dark:text-cyan-200"
                    : "border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400 dark:hover:border-slate-700 dark:hover:text-slate-200"
                }`}
              >
                <div>
                  <div className="font-semibold">{opt.label}</div>
                  <div className="text-[10px] text-slate-500">{opt.desc}</div>
                </div>
                {outlierMethod === opt.id && <Check size={14} className="text-cyan-700 dark:text-cyan-300" />}
              </button>
            ))}
          </div>
        </div>

        {/* Feature Scaling Card */}
        <div data-testid="scaling-handler-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-3 flex items-center justify-between">
            <span className="font-mono text-xs uppercase tracking-wider text-cyan-700 dark:text-cyan-300">Feature Scaling</span>
            <Badge className="border-slate-200 bg-slate-100 text-[10px] text-emerald-700 dark:border-slate-700 dark:bg-slate-800 dark:text-emerald-300">
              {profile.numeric_columns} Numeric Columns
            </Badge>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">Continuous feature scaling:</p>
          <div className="mt-3 space-y-1.5">
            {[
              { id: "standard", label: "StandardScaler", desc: "Mean = 0, Variance = 1" },
              { id: "minmax", label: "MinMaxScaler", desc: "Bounded in [0, 1] range" },
              { id: "robust", label: "RobustScaler", desc: "Median & IQR normalization" },
              { id: "none", label: "No Scaling", desc: "Keep unscaled features" },
            ].map((opt) => (
              <button
                key={opt.id}
                data-testid={`scaling-opt-${opt.id}`}
                onClick={() => setScalingMethod(opt.id)}
                className={`flex w-full items-center justify-between border px-3 py-2 text-left text-xs transition-colors ${
                  scalingMethod === opt.id
                    ? "border-cyan-600 bg-cyan-50 text-cyan-900 dark:border-cyan-400 dark:bg-cyan-400/10 dark:text-cyan-200"
                    : "border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400 dark:hover:border-slate-700 dark:hover:text-slate-200"
                }`}
              >
                <div>
                  <div className="font-semibold">{opt.label}</div>
                  <div className="text-[10px] text-slate-500">{opt.desc}</div>
                </div>
                {scalingMethod === opt.id && <Check size={14} className="text-cyan-700 dark:text-cyan-300" />}
              </button>
            ))}
          </div>
        </div>

        {/* Feature Encoding Card */}
        <div data-testid="encoding-handler-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-3 flex items-center justify-between">
            <span className="font-mono text-xs uppercase tracking-wider text-cyan-700 dark:text-cyan-300">Categorical Encoding</span>
            <Badge className="border-slate-200 bg-slate-100 text-[10px] text-indigo-700 dark:border-slate-700 dark:bg-slate-800 dark:text-indigo-300">
              {profile.categorical_columns} Categories
            </Badge>
          </div>
          <p className="text-xs text-slate-600 dark:text-slate-400">Convert strings to numeric tokens:</p>
          <div className="mt-3 space-y-1.5">
            {[
              { id: "onehot", label: "One-Hot Encoding", desc: "Binary dummy vectors" },
              { id: "label", label: "Label Encoding", desc: "Integer mapped categories" },
              { id: "ordinal", label: "Ordinal Encoding", desc: "Rank-ordered values" },
              { id: "target", label: "Target Encoding", desc: "Mean target probabilities" },
            ].map((opt) => (
              <button
                key={opt.id}
                data-testid={`encoding-opt-${opt.id}`}
                onClick={() => setEncodingMethod(opt.id)}
                className={`flex w-full items-center justify-between border px-3 py-2 text-left text-xs transition-colors ${
                  encodingMethod === opt.id
                    ? "border-cyan-600 bg-cyan-50 text-cyan-900 dark:border-cyan-400 dark:bg-cyan-400/10 dark:text-cyan-200"
                    : "border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 hover:text-slate-900 dark:border-slate-800 dark:bg-slate-950/40 dark:text-slate-400 dark:hover:border-slate-700 dark:hover:text-slate-200"
                }`}
              >
                <div>
                  <div className="font-semibold">{opt.label}</div>
                  <div className="text-[10px] text-slate-500">{opt.desc}</div>
                </div>
                {encodingMethod === opt.id && <Check size={14} className="text-cyan-700 dark:text-cyan-300" />}
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* Cleaning Pipeline Execution Log / Before & After */}
      {cleanResult && (
        <div data-testid="cleaning-result-panel" className="mt-4 border border-cyan-600/35 bg-cyan-50/70 p-5 dark:border-cyan-400/40 dark:bg-cyan-950/10">
          <div className="flex flex-wrap items-center justify-between gap-3 border-b border-cyan-600/20 pb-3 dark:border-cyan-400/20">
            <div className="flex items-center gap-2">
              <Sparkles size={16} className="text-cyan-700 dark:text-cyan-300" />
              <h3 className="font-heading text-sm font-bold text-slate-900 dark:text-slate-100">Cleaned Dataset Surface Ready</h3>
            </div>
            <div className="flex items-center gap-3 font-mono text-xs text-slate-600 dark:text-slate-400">
              <span>Cleaned Records: <strong className="text-cyan-700 dark:text-cyan-300">{cleanResult.cleaned_rows.toLocaleString()}</strong></span>
              <span>•</span>
              <span>Dimensions: <strong className="text-cyan-700 dark:text-cyan-300">{cleanResult.cleaned_columns}</strong></span>
              <span>•</span>
              <span>Imputed Cells: <strong className="text-emerald-600 dark:text-emerald-400">{cleanResult.missing_imputed}</strong></span>
            </div>
          </div>

          <div className="mt-3">
            <div className="font-mono text-[10px] uppercase tracking-wider text-slate-500">Pipeline Execution Steps:</div>
            <div className="mt-2 space-y-1">
              {cleanResult.pipeline_steps.map((step, idx) => (
                <div key={idx} className="flex items-center gap-2 text-xs text-slate-700 dark:text-slate-300 font-mono">
                  <span className="text-cyan-700 dark:text-cyan-400">[{idx + 1}]</span>
                  <span>{step}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      )}
    </section>
  );
}

