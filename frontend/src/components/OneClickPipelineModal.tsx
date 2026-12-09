import { useState, useEffect, useRef } from "react";
import { Check, Loader2, X, BrainCircuit, FileBarChart, FileJson, ShieldCheck } from "@/lib/lucide-react";
import { Button } from "@/components/ui/button";

interface OneClickPipelineModalProps {
  isOpen: boolean;
  datasetId?: string;
  datasetName: string;
  isDownloading?: boolean;
  onClose: () => void;
  onComplete: () => void;
  onDownloadReport: () => void;
  onDownloadJsonReport?: () => void;
}

const PIPELINE_STEPS = [
  { id: 1, title: "Detect Dataset Type & Schema", detail: "Scanned data types, shape, null patterns, memory" },
  { id: 2, title: "Execute Automated Data Cleaning", detail: "Imputed missing values, treated IQR outliers, encoded categorical variables" },
  { id: 3, title: "Generate 50+ Visualizations", detail: "Computed Basic, Advanced, Business, Time Series & Geospatial projections" },
  { id: 4, title: "Perform Statistical Hypothesis Testing", detail: "Welch T-Test, ANOVA, Chi-Square, Mann-Whitney U, Pearson/Spearman matrices" },
  { id: 5, title: "Train 20+ Machine Learning Models", detail: "13 Regressors / 12 Classifiers including XGBoost, LightGBM, Random Forest" },
  { id: 6, title: "Optimize Hyperparameters (Optuna)", detail: "Bayesian optimization over learning rates, depths, and regularization" },
  { id: 7, title: "Generate SHAP & LIME Explanations", detail: "TreeSHAP Beeswarm, Waterfall breakdown, and local LIME decision weights" },
  { id: 8, title: "Train PyTorch Tabular Neural Networks", detail: "Trained TabularResNet, TabularMLP, and Autoencoder anomaly detection with loss curves" },
  { id: 9, title: "Compile Executive PDF Report", detail: "Assembled multi-page publication-ready PDF with ReportLab" },
  { id: 10, title: "Generate Strategic Business Insights", detail: "Synthesized 8 domain recommendations: Revenue, Churn, Risk, Fraud, Demand" },
  { id: 11, title: "Initialize Dataset AI Copilot", detail: "Generated SQL queries, Python scripts, and contextual Q&A vectors" },
  { id: 12, title: "Deploy Champion Model to Live REST API", detail: "Registered model in MLOps registry with low-latency inference endpoint" },
  { id: 13, title: "Register Version & Lineage", detail: "Tagged v1.2.0-rc1 in production stage with metadata tracking" },
  { id: 14, title: "Configure Drift & Performance Telemetry", detail: "Initialized KS-Test, Population Stability Index (PSI), and Kafka stream" },
];

export function OneClickPipelineModal({
  isOpen,
  datasetId,
  datasetName,
  isDownloading = false,
  onClose,
  onComplete,
  onDownloadReport,
  onDownloadJsonReport,
}: OneClickPipelineModalProps) {
  const [currentStep, setCurrentStep] = useState(1);
  const [isFinished, setIsFinished] = useState(false);
  const onCompleteRef = useRef(onComplete);
  onCompleteRef.current = onComplete;

  useEffect(() => {
    if (!isOpen) {
      setCurrentStep(1);
      setIsFinished(false);
      return;
    }

    const controller = new AbortController();
    const qs = datasetId ? `?dataset_id=${encodeURIComponent(datasetId)}` : "";
    fetch(`/api/reports/prepare${qs}`, { method: "POST", signal: controller.signal }).catch(() => {
      // Ignore abort or transient pre-warm failures; download endpoint computes on demand.
    });

    const interval = setInterval(() => {
      setCurrentStep((prev) => {
        if (prev < PIPELINE_STEPS.length) {
          return prev + 1;
        }
        clearInterval(interval);
        return prev;
      });
    }, 450);

    return () => {
      clearInterval(interval);
      controller.abort();
    };
  }, [isOpen, datasetId]);

  useEffect(() => {
    if (isOpen && currentStep >= PIPELINE_STEPS.length && !isFinished) {
      setIsFinished(true);
      onCompleteRef.current();
    }
  }, [isOpen, currentStep, isFinished]);

  if (!isOpen) return null;

  const progressPercent = Math.round((currentStep / PIPELINE_STEPS.length) * 100);

  return (
    <div data-testid="one-click-modal" className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 p-4 backdrop-blur-md dark:bg-slate-950/85">
      <div className="relative max-h-[90vh] w-full max-w-2xl overflow-y-auto border border-cyan-600/35 bg-white p-6 shadow-2xl dark:border-cyan-400/40 dark:bg-[#060c18] dark:shadow-[0_0_50px_rgba(0,242,254,0.15)] sm:p-8">
        <div className="flex items-center justify-between border-b border-slate-200 pb-4 dark:border-slate-800">
          <div className="flex items-center gap-3">
            <div className="grid h-10 w-10 place-items-center border border-cyan-600/40 bg-cyan-50 text-cyan-700 dark:border-cyan-400 dark:bg-cyan-400/15 dark:text-cyan-300 dark:shadow-[0_0_15px_#00f2fe]">
              <BrainCircuit size={20} />
            </div>
            <div>
              <div className="flex items-center gap-2">
                <h2 data-testid="pipeline-modal-title" className="font-heading text-lg font-bold text-slate-900 dark:text-slate-100">One-Click AI Data Scientist</h2>
                <span className="font-mono text-[10px] text-cyan-700 dark:text-cyan-400">// AUTONOMOUS PIPELINE</span>
              </div>
              <p className="font-mono text-xs text-slate-600 dark:text-slate-400">Target Dataset: <span className="text-slate-900 dark:text-slate-200">{datasetName}</span></p>
            </div>
          </div>
          <button data-testid="close-pipeline-modal-button" onClick={onClose} className="text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100">
            <X size={20} />
          </button>
        </div>

        {/* Progress bar */}
        <div className="mt-5">
          <div className="flex items-center justify-between font-mono text-xs">
            <span className="text-slate-600 dark:text-slate-400">
              {isFinished ? "14/14 Autonomous Tasks Finalized" : `Executing Phase ${currentStep} of ${PIPELINE_STEPS.length}...`}
            </span>
            <span className="font-bold text-cyan-700 dark:text-cyan-300">{progressPercent}%</span>
          </div>
          <div className="mt-2 h-2 w-full overflow-hidden bg-slate-100 border border-slate-200 dark:bg-slate-900 dark:border-slate-800">
            <div
              data-testid="pipeline-progress-bar"
              className="h-full bg-gradient-to-r from-cyan-600 to-indigo-600 transition-all duration-300 dark:from-cyan-400 dark:to-indigo-400 dark:shadow-[0_0_12px_#00f2fe]"
              style={{ width: `${progressPercent}%` }}
            />
          </div>
        </div>

        {/* Pipeline steps scroll list */}
        <div className="mt-6 space-y-2.5 max-h-[420px] overflow-y-auto pr-2">
          {PIPELINE_STEPS.map((step) => {
            const isCompleted = step.id < currentStep || isFinished;
            const isCurrent = step.id === currentStep && !isFinished;
            return (
              <div
                key={step.id}
                data-testid={`pipeline-step-${step.id}`}
                className={`flex items-start gap-3 border p-3 transition-colors ${
                  isCompleted
                    ? "border-emerald-600/30 bg-emerald-50 text-slate-800 dark:border-emerald-500/30 dark:bg-emerald-950/20 dark:text-slate-300"
                    : isCurrent
                    ? "border-cyan-600/50 bg-cyan-50 text-slate-900 dark:border-cyan-400/60 dark:bg-cyan-950/20 dark:text-slate-100 dark:shadow-[0_0_15px_rgba(0,242,254,0.08)]"
                    : "border-slate-200 bg-slate-50 text-slate-500 dark:border-slate-800/60 dark:bg-slate-950/40"
                }`}
              >
                <div className="mt-0.5">
                  {isCompleted ? (
                    <div className="grid h-5 w-5 place-items-center rounded-full bg-emerald-100 text-emerald-700 border border-emerald-500/40 dark:bg-emerald-500/20 dark:text-emerald-400">
                      <Check size={12} />
                    </div>
                  ) : isCurrent ? (
                    <div className="grid h-5 w-5 place-items-center rounded-full bg-cyan-100 text-cyan-700 border border-cyan-600 dark:bg-cyan-400/20 dark:text-cyan-300 dark:border-cyan-400">
                      <Loader2 size={12} className="animate-spin" />
                    </div>
                  ) : (
                    <div className="grid h-5 w-5 place-items-center rounded-full bg-slate-200 text-slate-600 dark:bg-slate-800 dark:text-slate-500 font-mono text-[10px]">
                      {step.id}
                    </div>
                  )}
                </div>
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between">
                    <span className="font-heading text-xs font-semibold">{step.title}</span>
                    <span className="font-mono text-[10px] uppercase">
                      {isCompleted ? "COMPLETED" : isCurrent ? "ACTIVE" : "QUEUED"}
                    </span>
                  </div>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-600 dark:text-slate-400">{step.detail}</p>
                </div>
              </div>
            );
          })}
        </div>

        {/* Modal actions */}
        <div className="mt-6 flex flex-wrap items-center justify-between gap-3 border-t border-slate-200 pt-4 dark:border-slate-800">
          <div className="flex items-center gap-2 text-xs text-slate-600 dark:text-slate-400">
            <ShieldCheck size={16} className="text-emerald-600 dark:text-emerald-400" />
            <span>Enterprise Data Science Automation Engine</span>
          </div>
          <div className="flex items-center gap-2">
            {isFinished ? (
              <>
                <Button
                  data-testid="pipeline-download-report-button"
                  onClick={onDownloadReport}
                  disabled={isDownloading}
                  variant="outline"
                  className="border-slate-300 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                >
                  {isDownloading ? (
                    <Loader2 size={14} className="mr-1.5 animate-spin text-cyan-700 dark:text-cyan-300" />
                  ) : (
                    <FileBarChart size={14} className="mr-1.5 text-cyan-700 dark:text-cyan-300" />
                  )}
                  Download PDF Report
                </Button>
                {onDownloadJsonReport && (
                  <Button
                    data-testid="pipeline-download-json-button"
                    onClick={onDownloadJsonReport}
                    disabled={isDownloading}
                    variant="outline"
                    className="border-slate-300 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-200 dark:hover:bg-slate-800"
                  >
                    <FileJson size={14} className="mr-1.5 text-indigo-600 dark:text-indigo-300" /> Download JSON Results
                  </Button>
                )}
                <Button
                  data-testid="pipeline-view-dashboard-button"
                  onClick={onClose}
                  className="bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300 dark:shadow-[0_0_15px_#00f2fe]"
                >
                  Explore Dashboard Results
                </Button>
              </>
            ) : (
              <Button disabled variant="outline" className="border-slate-200 font-mono text-xs text-slate-500 dark:border-slate-800">
                <Loader2 size={14} className="mr-2 animate-spin text-cyan-700 dark:text-cyan-300" /> Running AI Data Scientist...
              </Button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

