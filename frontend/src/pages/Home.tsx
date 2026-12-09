import { useEffect, useRef, useState, type ChangeEvent, type DragEvent, type ReactNode, type SVGProps } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import {
  Activity,
  BarChart3,
  Bot,
  BrainCircuit,
  ChevronLeft,
  ChevronRight,
  CircleDot,
  Cpu,
  Database,
  Download,
  Eye,
  FileChartColumn,
  FileJson,
  FileSpreadsheet,
  Gauge,
  Layers3,
  Monitor,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  RefreshCw,
  Server,
  Sun,
  UploadCloud,
  Wand2,
  X,
  type LucideProps,
} from "@/lib/lucide-react";
import { toast } from "sonner";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { apiGet, apiPost, uploadDatasetWithProgress } from "@/lib/api";
import { useTheme, type ThemeMode } from "@/lib/theme-context";
import type { DatasetProfile, DatasetRowsResponse } from "@/types/analytics";

// Component sections
import { DataSourcesModal } from "@/components/DataSourcesModal";
import { OneClickPipelineModal } from "@/components/OneClickPipelineModal";
import { DataCleaningSection } from "@/components/DataCleaningSection";
import { StatisticalSection } from "@/components/StatisticalSection";
import { VisualizationsSection } from "@/components/VisualizationsSection";
import { AutoMLSection } from "@/components/AutoMLSection";
import { XAISection } from "@/components/XAISection";
import { DeepLearningSection } from "@/components/DeepLearningSection";
import { CopilotSection } from "@/components/CopilotSection";
import { MLOpsSection } from "@/components/MLOpsSection";

const sampleOptions = [
  { id: "healthcare", label: "Healthcare", detail: "Clinical risk & readmissions" },
  { id: "financial", label: "Financial", detail: "Credit risk & margins" },
  { id: "ecommerce", label: "E-commerce", detail: "Omnichannel orders & churn" },
  { id: "sensors", label: "IoT Sensors", detail: "Vibration telemetry & anomalies" },
  { id: "timeseries", label: "Time Series", detail: "Retail demand & seasonality" },
  { id: "computervision", label: "Computer Vision", detail: "Medical scan features" },
  { id: "nlp", label: "Text / NLP", detail: "Sentiment & customer reviews" },
  { id: "audio", label: "Acoustic Audio", detail: "Spectrograms & frequency" },
] as const;

const initialProfile: DatasetProfile = {
  id: "preview-healthcare-cohort",
  name: "Clinical Patient Outcomes · EHR Cohort",
  source: "Default Clinical Workspace",
  file_type: "CSV",
  rows: 12840,
  columns: 9,
  memory_bytes: 842000,
  memory_str: "822.3 KB",
  completeness_score: 98.4,
  consistency_score: 96.1,
  uniqueness_score: 99.8,
  data_quality_score: 97.4,
  readiness_score: 96.8,
  health_score: 97.4,
  missing_cells: 184,
  duplicate_rows: 12,
  anomaly_count: 15,
  numeric_columns: 6,
  categorical_columns: 2,
  datetime_columns: 1,
  text_columns: 0,
  detected_problem_type: "Classification",
  suggested_target: "readmitted",
  target_distribution: [
    { label: "0 (Not Readmitted)", count: 8520 },
    { label: "1 (Readmitted)", count: 4320 },
  ],
  column_profiles: [
    { name: "patient_id", dtype: "text", missing: 0, missing_pct: 0, unique: 12840, sample_values: ["P-1001", "P-1002"], min_value: null, max_value: null, mean: null, std: null, skewness: null, kurtosis: null },
    { name: "age", dtype: "numeric", missing: 0, missing_pct: 0, unique: 68, sample_values: ["58", "34"], min_value: "18", max_value: "89", mean: 52.4, std: 14.8, skewness: 0.12, kurtosis: -0.45 },
    { name: "bmi", dtype: "numeric", missing: 24, missing_pct: 0.2, unique: 184, sample_values: ["24.2", "28.5"], min_value: "18.2", max_value: "44.1", mean: 27.6, std: 4.8, skewness: 0.38, kurtosis: 0.15 },
    { name: "department", dtype: "categorical", missing: 0, missing_pct: 0, unique: 5, sample_values: ["Cardiology", "Neurology"], min_value: null, max_value: null, mean: null, std: null, skewness: null, kurtosis: null },
    { name: "blood_pressure", dtype: "numeric", missing: 0, missing_pct: 0, unique: 55, sample_values: ["120", "135"], min_value: "95", max_value: "180", mean: 128.4, std: 16.2, skewness: 0.42, kurtosis: 0.28 },
    { name: "glucose_level", dtype: "numeric", missing: 45, missing_pct: 0.4, unique: 110, sample_values: ["95", "142"], min_value: "70", max_value: "260", mean: 114.2, std: 32.5, skewness: 1.12, kurtosis: 1.45 },
    { name: "risk_score", dtype: "numeric", missing: 0, missing_pct: 0, unique: 88, sample_values: ["0.32", "0.84"], min_value: "0.05", max_value: "0.98", mean: 0.44, std: 0.24, skewness: 0.28, kurtosis: -0.62 },
    { name: "wait_minutes", dtype: "numeric", missing: 15, missing_pct: 0.1, unique: 70, sample_values: ["24", "45"], min_value: "5", max_value: "120", mean: 38.6, std: 21.4, skewness: 0.85, kurtosis: 0.65 },
    { name: "readmitted", dtype: "numeric", missing: 0, missing_pct: 0, unique: 2, sample_values: ["0", "1"], min_value: "0", max_value: "1", mean: 0.34, std: 0.47, skewness: 0.68, kurtosis: -1.54 },
  ],
  histogram_column: "blood_pressure",
  histogram: [
    { label: "95–110", count: 1820 },
    { label: "110–125", count: 3840 },
    { label: "125–140", count: 4120 },
    { label: "140–155", count: 1980 },
    { label: "155–170", count: 820 },
    { label: "170–180", count: 260 },
  ],
  category_column: "department",
  category_breakdown: [
    { label: "Cardiology", count: 4220 },
    { label: "Neurology", count: 3140 },
    { label: "Oncology", count: 2680 },
    { label: "Emergency", count: 1820 },
    { label: "Pediatrics", count: 980 },
  ],
  correlation_columns: ["age", "bmi", "blood_pressure", "glucose_level", "risk_score", "wait_minutes"],
  pearson_matrix: [
    [1.0, 0.28, 0.45, 0.34, 0.58, 0.12],
    [0.28, 1.0, 0.38, 0.42, 0.46, 0.08],
    [0.45, 0.38, 1.0, 0.51, 0.64, 0.22],
    [0.34, 0.42, 0.51, 1.0, 0.59, 0.18],
    [0.58, 0.46, 0.64, 0.59, 1.0, 0.25],
    [0.12, 0.08, 0.22, 0.18, 0.25, 1.0],
  ],
  spearman_matrix: [
    [1.0, 0.26, 0.42, 0.32, 0.55, 0.11],
    [0.26, 1.0, 0.36, 0.39, 0.44, 0.07],
    [0.42, 0.36, 1.0, 0.48, 0.61, 0.20],
    [0.32, 0.39, 0.48, 1.0, 0.56, 0.16],
    [0.55, 0.44, 0.61, 0.56, 1.0, 0.23],
    [0.11, 0.07, 0.20, 0.16, 0.23, 1.0],
  ],
  kendall_matrix: [
    [1.0, 0.19, 0.32, 0.24, 0.41, 0.08],
    [0.19, 1.0, 0.27, 0.29, 0.33, 0.05],
    [0.32, 0.27, 1.0, 0.36, 0.46, 0.15],
    [0.24, 0.29, 0.36, 1.0, 0.42, 0.12],
    [0.41, 0.33, 0.46, 0.42, 1.0, 0.17],
    [0.08, 0.05, 0.15, 0.12, 0.17, 1.0],
  ],
  insights: [
    "9 clinical dimensions detected across 12,840 patient records.",
    "97% composite data health — high completeness (98.4%) and uniqueness (99.8%).",
    "Automated detection classified problem as: Binary Classification (Target: 'readmitted').",
    "Strongest feature correlation: blood_pressure & risk_score (r = 0.64).",
    "15 potential clinical outliers flagged via IQR for physician review.",
  ],
  preview: [
    { patient_id: "P-1001", age: 58, bmi: 28.4, department: "Cardiology", blood_pressure: 138, glucose_level: 112, risk_score: 0.78, wait_minutes: 42, readmitted: 1 },
    { patient_id: "P-1002", age: 34, bmi: 22.1, department: "Neurology", blood_pressure: 118, glucose_level: 94, risk_score: 0.24, wait_minutes: 18, readmitted: 0 },
    { patient_id: "P-1003", age: 71, bmi: 31.2, department: "Cardiology", blood_pressure: 152, glucose_level: 148, risk_score: 0.89, wait_minutes: 65, readmitted: 1 },
    { patient_id: "P-1004", age: 45, bmi: 26.5, department: "Oncology", blood_pressure: 124, glucose_level: 104, risk_score: 0.52, wait_minutes: 31, readmitted: 0 },
    { patient_id: "P-1005", age: 63, bmi: 29.8, department: "Emergency", blood_pressure: 144, glucose_level: 132, risk_score: 0.81, wait_minutes: 54, readmitted: 1 },
  ],
};

const MAX_DATASET_BYTES = 2 * 1024 * 1024 * 1024; // 2 GB

const COMMAND_MODULES = [
  { id: "overview", label: "01 / Ingest Overview", icon: Gauge },
  { id: "profiling", label: "02 / Automated Profiling", icon: Database },
  { id: "cleaning", label: "03 / Data Cleaning", icon: Wand2 },
  { id: "statistics", label: "04 / Statistical Inference", icon: CalculatorIcon },
  { id: "visualizations", label: "05 / 50+ Visualizations", icon: BarChart3 },
  { id: "automl", label: "06 / AutoML Leaderboard", icon: BrainCircuit },
  { id: "xai", label: "07 / Explainable AI (SHAP)", icon: Eye },
  { id: "deeplearning", label: "08 / Tabular Deep Learning", icon: Cpu },
  { id: "copilot", label: "09 / AI Copilot & Insights", icon: Bot },
  { id: "mlops", label: "10 / MLOps & Real-Time", icon: Server },
] as const;

function formatFileSize(bytes: number): string {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / 1024).toFixed(1)} KB`;
}

export default function Home() {
  const queryClient = useQueryClient();
  const { theme, setTheme } = useTheme();
  const fileInputRef = useRef<HTMLInputElement>(null);
  const [profile, setProfile] = useState<DatasetProfile>(initialProfile);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploadProgress, setUploadProgress] = useState<number | null>(null);
  const [isDragging, setIsDragging] = useState(false);
  const [activeNav, setActiveNav] = useState("overview");
  const [mountedSections, setMountedSections] = useState<Record<string, boolean>>({});
  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() =>
    typeof window !== "undefined" ? window.innerWidth >= 1024 : true
  );

  // Modals & download state
  const [sourcesModalOpen, setSourcesModalOpen] = useState(false);
  const [pipelineModalOpen, setPipelineModalOpen] = useState(false);
  const [downloadingFormat, setDownloadingFormat] = useState<"pdf" | "json" | null>(null);

  const toggleSidebar = (next?: boolean) => {
    setSidebarOpen((prev) => (typeof next === "boolean" ? next : !prev));
    setTimeout(() => {
      window.dispatchEvent(new Event("resize"));
    }, 220);
  };

  // Prefetch modules 06-10 in background when dataset changes so tab switches are instant
  useEffect(() => {
    if (!profile.id) return;
    const id = profile.id;
    const encodedId = encodeURIComponent(id);
    void queryClient.prefetchQuery({
      queryKey: ["automl-run", id],
      queryFn: () => apiGet(`/automl/latest?dataset_id=${encodedId}`),
    });
    void queryClient.prefetchQuery({
      queryKey: ["xai-suite", id],
      queryFn: () => apiGet(`/explainability/xai?dataset_id=${encodedId}`),
    });
    void queryClient.prefetchQuery({
      queryKey: ["tabular-deep-learning", id],
      queryFn: () => apiGet(`/explainability/deep-learning?dataset_id=${encodedId}`),
    });
    void queryClient.prefetchQuery({
      queryKey: ["business-insights", id],
      queryFn: () => apiGet(`/copilot/insights?dataset_id=${encodedId}`),
    });
    void queryClient.prefetchQuery({
      queryKey: ["mlops-drift", id],
      queryFn: () => apiGet(`/mlops/drift?dataset_id=${encodedId}`),
    });
    void queryClient.prefetchQuery({
      queryKey: ["mlops-deployments"],
      queryFn: () => apiGet("/mlops/deployments"),
    });
  }, [profile.id, queryClient]);

  // Analyze file upload mutation (supports chunked streaming up to 2 GB and .R/.RDS/.RData)
  const analyzeMutation = useMutation({
    mutationFn: (payload: File | string) => {
      if (payload instanceof File) {
        setUploadProgress(0);
        return uploadDatasetWithProgress<DatasetProfile>(payload, (pct) => setUploadProgress(pct));
      }
      return apiPost<DatasetProfile>(`/datasets/sample/${payload}`);
    },
    onSuccess: (nextProfile) => {
      setProfile(nextProfile);
      setSelectedFile(null);
      setUploadProgress(null);
      toast.success("Dataset Profiled!", {
        description: `${nextProfile.rows.toLocaleString()} rows mapped across ${nextProfile.columns} fields.`,
      });
    },
    onError: (err: unknown) => {
      setUploadProgress(null);
      const detail =
        typeof err === "object" && err !== null && "body" in err && typeof (err as { body?: { detail?: string } }).body?.detail === "string"
          ? (err as { body: { detail: string } }).body.detail
          : "Verify file format and try again.";
      toast.error("Analysis could not start", { description: detail });
    },
  });

  const selectFile = (file: File | undefined) => {
    if (!file) return;
    const accepted = /\.(csv|data|dat|xlsx?|json|parquet|pq|txt|tsv|r|rds|rdata|rda)$/i.test(file.name);
    if (!accepted) {
      toast.error("Unsupported file format", { description: "Supported: CSV, Excel, JSON, Parquet, TXT, R (.r/.rds/.rdata)" });
      return;
    }
    if (file.size > MAX_DATASET_BYTES) {
      toast.error("File exceeds 2 GB limit", { description: `Selected file is ${formatFileSize(file.size)}. Maximum supported is 2.00 GB.` });
      return;
    }
    setSelectedFile(file);
    toast.info("File Ready", { description: `${file.name} (${formatFileSize(file.size)}) queued for automated analysis.` });
  };

  const handleFileChange = (e: ChangeEvent<HTMLInputElement>) => selectFile(e.target.files?.[0]);
  const handleDrop = (e: DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setIsDragging(false);
    selectFile(e.dataTransfer.files?.[0]);
  };

  const runAnalysis = () => {
    if (!selectedFile) return;
    analyzeMutation.mutate(selectedFile);
  };

  const runSample = (kind: string) => analyzeMutation.mutate(kind);

  const downloadReport = async (format: "pdf" | "json") => {
    if (downloadingFormat !== null) return;
    const isPdf = format === "pdf";
    setDownloadingFormat(format);
    const toastId = toast.loading(isPdf ? "Generating Complete Results PDF…" : "Exporting Complete Results JSON…");
    try {
      const res = await fetch(`/api/reports/${format}?dataset_id=${encodeURIComponent(profile.id)}`);
      if (!res.ok) {
        const err = await res.json().catch(() => null);
        const reason =
          (err && typeof err.detail === "string" && err.detail) ||
          res.statusText ||
          `HTTP ${res.status} (server timeout or busy)`;
        toast.dismiss(toastId);
        toast.error(`${format.toUpperCase()} export failed: ${reason}`);
        return;
      }
      const blob = await res.blob();
      if (blob.size === 0) {
        toast.dismiss(toastId);
        toast.error(`${format.toUpperCase()} export failed: Empty response received.`);
        return;
      }
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      const safeName = profile.name.replace(/\s+/g, "_");
      link.download = `DataPilot_Complete_Results_${safeName}.${format}`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
      toast.dismiss(toastId);
      toast.success(isPdf ? "Complete Results PDF downloaded!" : "Complete Results JSON downloaded!");
    } catch (e: unknown) {
      toast.dismiss(toastId);
      toast.error(`Download error: ${e instanceof Error ? e.message : String(e)}`);
    } finally {
      setDownloadingFormat(null);
    }
  };

  const scrollToSection = (id: string) => {
    setActiveNav(id);
    setMountedSections((prev) => (prev[id] ? prev : { ...prev, [id]: true }));
    requestAnimationFrame(() => {
      window.scrollTo({ top: 0, behavior: "smooth" });
    });
    if (typeof window !== "undefined" && window.innerWidth < 1024) {
      toggleSidebar(false);
    }
  };

  const activeModuleIndex = COMMAND_MODULES.findIndex((m) => m.id === activeNav);
  const prevModule = activeModuleIndex > 0 ? COMMAND_MODULES[activeModuleIndex - 1] : null;
  const nextModule =
    activeModuleIndex >= 0 && activeModuleIndex < COMMAND_MODULES.length - 1
      ? COMMAND_MODULES[activeModuleIndex + 1]
      : null;

  const [previewPage, setPreviewPage] = useState(0);
  const [previewPageSize, setPreviewPageSize] = useState(100);

  useEffect(() => {
    setPreviewPage(0);
    setPreviewPageSize((profile?.rows ?? 0) > 100 ? 100 : 0);
  }, [profile?.id, profile?.rows]);

  const effectiveLimit = previewPageSize > 0 ? previewPageSize : (profile?.rows ?? 0) > 2000 ? 500 : 0;
  const effectiveOffset = effectiveLimit > 0 ? previewPage * effectiveLimit : 0;

  const { data: fullRowsData, isFetching: loadingFullRows } = useQuery({
    queryKey: ["dataset-rows", profile?.id, profile?.rows, profile?.columns, effectiveOffset, effectiveLimit],
    queryFn: () =>
      apiGet<DatasetRowsResponse>(
        `/datasets/rows/${profile!.id}?offset=${effectiveOffset}&limit=${effectiveLimit}`
      ),
    enabled: Boolean(profile?.id),
  });

  const totalDatasetRows = fullRowsData?.total_rows ?? profile.rows;
  const totalPreviewPages = effectiveLimit > 0 ? Math.max(1, Math.ceil(totalDatasetRows / effectiveLimit)) : 1;
  const displayRows = fullRowsData?.rows && fullRowsData.rows.length > 0 ? fullRowsData.rows : profile.preview;
  const previewCols =
    fullRowsData?.columns && fullRowsData.columns.length > 0
      ? fullRowsData.columns
      : displayRows.length > 0
        ? Object.keys(displayRows[0])
        : [];

  return (
    <div data-testid="analytics-dashboard" className="min-h-svh bg-slate-50 text-slate-800 selection:bg-cyan-600 selection:text-white dark:bg-[#030712] dark:text-slate-200 dark:selection:bg-cyan-300 dark:selection:text-slate-950 transition-colors">
      {/* Universal Sticky Header */}
      <header data-testid="dashboard-header" className="sticky top-0 z-30 border-b border-slate-200 bg-white/95 backdrop-blur-md dark:border-slate-800 dark:bg-[#030712]/95">
        <div className="flex min-h-16 flex-wrap items-center justify-between gap-4 px-4 py-2 sm:px-6 lg:px-8">
          <div className="flex min-w-0 items-center gap-3">
            <Button
              type="button"
              variant="outline"
              size="sm"
              data-testid="sidebar-toggle-button"
              aria-expanded={sidebarOpen}
              aria-controls="dashboard-sidebar"
              aria-label={sidebarOpen ? "Close Left Navigation Bar" : "Open Left Navigation Bar"}
              onClick={() => toggleSidebar()}
              title={sidebarOpen ? "Close Left Navigation Bar" : "Open Left Navigation Bar"}
              className="h-9 w-9 shrink-0 border-slate-300 bg-white p-0 font-mono text-[11px] font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900/80 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              {sidebarOpen ? (
                <PanelLeftClose size={15} className="text-cyan-700 dark:text-cyan-300" />
              ) : (
                <PanelLeftOpen size={15} className="text-cyan-700 dark:text-cyan-300" />
              )}
            </Button>
            <div data-testid="brand-mark" className="grid h-9 w-9 shrink-0 place-items-center border border-cyan-600/30 bg-cyan-50 text-cyan-700 shadow-xs dark:border-cyan-300/40 dark:bg-cyan-300/10 dark:text-cyan-200 dark:shadow-[0_0_20px_rgba(0,242,254,0.15)]">
              <Layers3 size={18} />
            </div>
            <div className="min-w-0">
              <div data-testid="brand-name" className="font-heading text-sm font-bold tracking-wide text-slate-900 dark:text-slate-50">
                DATAPILOT <span className="font-mono text-[10px] text-cyan-700 dark:text-cyan-300">/ AI 2.0</span>
              </div>
              <div data-testid="brand-status" className="hidden font-mono text-[9px] uppercase tracking-[0.15em] text-slate-500 dark:text-slate-400 sm:block whitespace-nowrap">
                Universal Analytics &amp; Explainable AI Platform
              </div>
            </div>
            <div className="hidden flex-col justify-center gap-0.5 border-l border-slate-200 pl-4 md:flex dark:border-slate-800">
              <div data-testid="dataset-status-indicator" className="flex shrink-0 items-center gap-2 font-mono text-[10px] uppercase tracking-[0.14em] text-slate-500 dark:text-slate-400">
                <span className="relative flex h-2 w-2">
                  <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
                  <span className="relative inline-flex rounded-full h-2 w-2 bg-emerald-500"></span>
                </span>
                Engine Online (Kafka Stream)
              </div>
              <div data-testid="active-dataset-indicator" className="font-mono text-[9px] uppercase tracking-[0.1em] text-cyan-700 dark:text-cyan-300 whitespace-normal break-words">
                {profile.name}
              </div>
            </div>
          </div>

          <div className="ml-auto flex shrink-0 flex-wrap items-center justify-end gap-2.5">
            {/* Theme Switcher: Light / Dark / System Default */}
            <div
              data-testid="theme-switcher"
              role="group"
              aria-label="Theme preference"
              className="flex items-center rounded-md border border-slate-300 bg-slate-100 p-0.5 dark:border-slate-700 dark:bg-slate-900/90"
            >
              {(
                [
                  { id: "light", label: "Light", icon: Sun },
                  { id: "dark", label: "Dark", icon: Moon },
                  { id: "system", label: "System", icon: Monitor },
                ] as const satisfies ReadonlyArray<{ id: ThemeMode; label: string; icon: typeof Sun }>
              ).map((opt) => {
                const Icon = opt.icon;
                const active = theme === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    data-testid={`theme-option-${opt.id}`}
                    onClick={() => setTheme(opt.id)}
                    title={`Switch to ${opt.label === "System" ? "System Default" : `${opt.label} Mode`}`}
                    aria-pressed={active}
                    className={`flex shrink-0 items-center gap-1 whitespace-nowrap rounded px-2.5 py-1 font-mono text-[10px] font-semibold uppercase tracking-wider transition-colors ${
                      active
                        ? "bg-white text-cyan-700 shadow-xs dark:bg-cyan-400/20 dark:text-cyan-200"
                        : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                    }`}
                  >
                    <Icon size={12} />
                    <span className="hidden xl:inline">{opt.label}</span>
                  </button>
                );
              })}
            </div>

            {/* View Mode Switcher: Split Modules vs Normal Full-Page View */}
            <Button
              data-testid="open-sources-button"
              onClick={() => setSourcesModalOpen(true)}
              variant="outline"
              className="h-9 border-slate-300 bg-white text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900/80 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Database size={14} className="mr-1.5 text-cyan-700 dark:text-cyan-300" />
              <span className="hidden sm:inline">Data Sources</span>
            </Button>

            <Button
              data-testid="header-pdf-report-button"
              onClick={() => downloadReport("pdf")}
              disabled={downloadingFormat !== null}
              variant="outline"
              title="Download complete one-by-one results PDF"
              className="h-9 border-slate-300 bg-white text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900/80 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <Download size={14} className="mr-1.5 text-cyan-700 dark:text-cyan-300" />
              <span className="hidden md:inline">{downloadingFormat === "pdf" ? "Exporting…" : "Export PDF"}</span>
            </Button>

            <Button
              data-testid="header-json-report-button"
              onClick={() => downloadReport("json")}
              disabled={downloadingFormat !== null}
              variant="outline"
              title="Download complete one-by-one results JSON"
              className="h-9 border-slate-300 bg-white text-xs font-semibold text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-900/80 dark:text-slate-200 dark:hover:bg-slate-800"
            >
              <FileJson size={14} className="mr-1.5 text-indigo-600 dark:text-indigo-300" />
              <span className="hidden xl:inline">{downloadingFormat === "json" ? "Exporting…" : "Results JSON"}</span>
            </Button>

            <Button
              data-testid="run-one-click-button"
              onClick={() => setPipelineModalOpen(true)}
              className="h-9 rounded-md bg-cyan-600 px-3.5 text-xs font-bold text-white shadow-sm hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:shadow-[0_0_20px_rgba(0,242,254,0.3)] dark:hover:bg-cyan-300"
            >
              <BrainCircuit size={15} className="mr-1.5" />
              <span>One-Click AI Data Scientist</span>
            </Button>
          </div>
        </div>
      </header>

      {/* Main Command Center Layout */}
      <div className="relative mx-auto flex max-w-[1720px]">
        {/* Mobile Drawer Backdrop */}
        {sidebarOpen && (
          <div
            data-testid="sidebar-backdrop"
            onClick={() => toggleSidebar(false)}
            className="fixed inset-0 top-16 z-30 bg-slate-950/45 backdrop-blur-[1px] lg:hidden"
          />
        )}

        {/* Tactical Navigation Sidebar (Collapsible Left Open/Close Bar) */}
        {sidebarOpen && (
          <aside
            id="dashboard-sidebar"
            data-testid="dashboard-sidebar"
            className="fixed inset-y-0 top-16 left-0 z-40 h-[calc(100vh-4rem)] w-72 shrink-0 overflow-y-auto border-r border-slate-200 bg-white px-4 py-6 shadow-2xl transition-all lg:sticky lg:top-16 lg:z-auto lg:w-64 lg:bg-transparent lg:py-7 lg:shadow-none dark:border-slate-800 dark:bg-[#030712] dark:lg:bg-transparent"
          >
            <div className="mb-4 flex items-center justify-between px-3">
              <span className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500 dark:text-slate-500">Command Modules</span>
            </div>
          <nav className="space-y-1">
            {COMMAND_MODULES.map((item) => {
              const Icon = item.icon;
              const active = activeNav === item.id;
              return (
                <button
                  key={item.id}
                  data-testid={`nav-${item.id}-button`}
                  onClick={() => scrollToSection(item.id)}
                  className={`flex w-full items-center gap-3 border-l-2 px-3 py-2 text-left font-mono text-xs transition-colors ${
                    active
                      ? "border-cyan-600 bg-cyan-50 text-cyan-800 font-bold dark:border-cyan-300 dark:bg-cyan-300/10 dark:text-cyan-200"
                      : "border-transparent text-slate-600 hover:bg-slate-100 hover:text-slate-900 dark:text-slate-500 dark:hover:bg-slate-900/60 dark:hover:text-slate-200"
                  }`}
                >
                  <Icon size={14} className={active ? "text-cyan-700 dark:text-cyan-300" : "text-slate-500"} />
                  <span className="whitespace-normal leading-tight">{item.label}</span>
                  {active && <ChevronRight size={13} className="ml-auto text-cyan-700 dark:text-cyan-300" />}
                </button>
              );
            })}
          </nav>

          <div className="mt-8 border-t border-slate-200 pt-5 dark:border-slate-800">
            <div className="px-3 font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500 dark:text-slate-600">Autonomous Pipeline</div>
            <div data-testid="pipeline-status-list" className="mt-3 space-y-2.5 px-3 text-xs text-slate-600 dark:text-slate-500 font-mono">
              {[
                ["Ingest & Detection", "ACTIVE"],
                ["Imputation & Scaling", "ACTIVE"],
                ["50+ Chart Synthesis", "READY"],
                ["20+ Model Tournament", "READY"],
                ["SHAP & Saliency", "READY"],
                ["MLOps REST Serving", "READY"],
              ].map(([lbl, st]) => (
                <div key={lbl} className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-slate-600 dark:text-slate-400">
                    <span className="h-1.5 w-1.5 rounded-full bg-emerald-500 dark:bg-emerald-400" /> {lbl}
                  </span>
                  <span className="text-[10px] text-cyan-700 dark:text-cyan-300">{st}</span>
                </div>
              ))}
            </div>
          </div>
          </aside>
        )}

        {/* Center Main Stage */}
        <main className="min-w-0 flex-1 px-4 py-7 sm:px-6 lg:px-10 lg:py-10">
          {activeNav && (
            <div
              data-testid="split-module-bar"
              className="mb-6 flex flex-wrap items-center justify-between gap-3 border border-slate-200 bg-white px-4 py-2.5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/70"
            >
              <div className="flex items-center gap-2 font-mono text-xs">
                <Badge className="border-cyan-600/30 bg-cyan-50 text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">
                  {COMMAND_MODULES[activeModuleIndex]?.label || "01 / Ingest Overview"}
                </Badge>
                <span className="hidden sm:inline text-[11px] text-slate-500">
                  Module {activeModuleIndex + 1} of {COMMAND_MODULES.length}
                </span>
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={!prevModule}
                  onClick={() => prevModule && scrollToSection(prevModule.id)}
                  className="h-8 font-mono text-xs"
                >
                  <ChevronLeft size={13} className="mr-1" />
                  <span className="hidden sm:inline">{prevModule ? prevModule.label.split("/")[0].trim() : "Prev"}</span>
                </Button>
                <Button
                  type="button"
                  size="sm"
                  variant="outline"
                  disabled={!nextModule}
                  onClick={() => nextModule && scrollToSection(nextModule.id)}
                  className="h-8 font-mono text-xs"
                >
                  <span className="hidden sm:inline">{nextModule ? nextModule.label.split("/")[0].trim() : "Next"}</span>
                  <ChevronRight size={13} className="ml-1" />
                </Button>
              </div>
            </div>
          )}

          {/* ======================================================== */}
          {/* 1. OVERVIEW & INGESTION HERO */}
          {/* ======================================================== */}
          {activeNav === "overview" && (
          <section id="overview" data-testid="overview-section" className="scroll-mt-24">
            <div className="mb-8 flex flex-col justify-between gap-6 xl:flex-row xl:items-end">
              <div>
                <div data-testid="overview-eyebrow" className="mb-3 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.24em] text-cyan-700 dark:text-cyan-300">
                  <CircleDot size={12} /> Autonomous AI Data Science Workspace <span className="text-slate-400 dark:text-slate-700">//</span> Enterprise v2.0
                </div>
                <h1 data-testid="overview-title" className="max-w-4xl font-heading text-4xl font-extrabold leading-[1.05] tracking-tight text-slate-900 dark:text-slate-50 sm:text-5xl">
                  Universal Analytics, <span className="text-cyan-700 dark:text-cyan-300">AutoML &amp; Explainable AI</span>
                </h1>
                <p data-testid="overview-description" className="mt-4 max-w-3xl text-sm leading-7 text-slate-600 dark:text-slate-400 sm:text-base">
                  Upload any CSV, Excel, Parquet, or JSON dataset. Instantly receive full profiling, cleaning, 50+ visualizations, 20+ ML models, SHAP interpretability, PyTorch tabular neural networks, and downloadable executive reports.
                </p>
              </div>

              <div data-testid="processing-status" className="flex items-center gap-3 border border-slate-200 bg-white px-4 py-3 font-mono text-[10px] uppercase tracking-[0.14em] text-slate-600 shadow-xs dark:border-slate-800 dark:bg-slate-900/60 dark:text-slate-400">
                <Activity size={15} className={analyzeMutation.isPending ? "animate-pulse text-amber-500 dark:text-amber-300" : "text-emerald-600 dark:text-emerald-400"} />
                {analyzeMutation.isPending ? "Profiling Dataset..." : "Ready for Influx"}
                <span className="text-slate-300 dark:text-slate-700">&bull;</span> {profile.file_type} mode
              </div>
            </div>

            {/* Universal Dropzone Banner */}
            <div data-testid="upload-workspace" className="relative overflow-hidden border border-cyan-600/25 bg-[linear-gradient(110deg,rgba(255,255,255,0.98),rgba(236,254,255,0.85))] p-5 shadow-sm dark:border-cyan-400/30 dark:bg-[linear-gradient(110deg,rgba(15,23,42,0.96),rgba(6,18,32,0.9))] dark:shadow-[0_0_35px_rgba(0,242,254,0.06)] sm:p-7">
              <div className="relative grid gap-8 xl:grid-cols-[1.15fr_0.85fr] xl:items-center">
                <div>
                  <div data-testid="upload-kicker" className="mb-3 font-mono text-[10px] uppercase tracking-[0.22em] text-cyan-700 dark:text-cyan-300">
                    01 / Universal Data Influx
                  </div>
                  <h2 data-testid="upload-title" className="font-heading text-2xl font-bold text-slate-900 dark:text-slate-50 sm:text-3xl">
                    Drop Any Dataset. Receive Instant Intelligence.
                  </h2>
                  <p data-testid="upload-description" className="mt-3 max-w-xl text-sm leading-6 text-slate-600 dark:text-slate-400">
                    Supports CSV, Excel (.xlsx, .xls), JSON, Parquet, TXT, R Datasets (.r, .rds, .rdata), REST APIs, Google Sheets &amp; SQL Databases up to 2 GB.
                  </p>

                  <div className="mt-6 flex flex-wrap gap-3">
                    <Button
                      data-testid="upload-file-button"
                      onClick={() => fileInputRef.current?.click()}
                      className="bg-cyan-600 px-4 font-bold text-white shadow-sm hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:shadow-[0_0_16px_rgba(0,242,254,0.2)] dark:hover:bg-cyan-300"
                    >
                      <UploadCloud size={16} className="mr-1.5" /> Select Local File
                    </Button>

                    <Button
                      data-testid="open-remote-modal-btn"
                      onClick={() => setSourcesModalOpen(true)}
                      variant="outline"
                      className="border-slate-300 bg-white text-slate-700 hover:bg-slate-100 dark:border-slate-700 dark:bg-slate-950/70 dark:text-slate-200 dark:hover:bg-slate-800"
                    >
                      <Database size={15} className="mr-1.5 text-cyan-700 dark:text-cyan-300" /> Connect API / SQL / Cloud
                    </Button>

                    {selectedFile && (
                      <Button
                        data-testid="run-analysis-button"
                        onClick={runAnalysis}
                        disabled={analyzeMutation.isPending}
                        className="bg-emerald-600 font-bold text-white hover:bg-emerald-700 dark:bg-emerald-500 dark:text-slate-950 dark:hover:bg-emerald-400 dark:shadow-[0_0_15px_#10b981]"
                      >
                        <RefreshCw size={15} className={`mr-1.5 ${analyzeMutation.isPending ? "animate-spin" : ""}`} />
                        {analyzeMutation.isPending ? "Profiling..." : "Run Analysis"}
                      </Button>
                    )}

                    <input
                      ref={fileInputRef}
                      data-testid="upload-csv-input"
                      type="file"
                      accept=".csv,.data,.dat,.xlsx,.xls,.json,.parquet,.pq,.txt,.tsv,.r,.rds,.rdata,.rda"
                      onChange={handleFileChange}
                      className="hidden"
                    />
                  </div>

                  {selectedFile && (
                    <div data-testid="selected-file-indicator" className="mt-4 max-w-md font-mono text-xs text-cyan-800 border border-cyan-600/30 bg-cyan-50 p-2 dark:text-cyan-300 dark:border-cyan-400/30 dark:bg-cyan-950/30">
                      <div className="flex items-center gap-2">
                        <FileSpreadsheet size={14} />
                        <span className="truncate">{selectedFile.name} ({formatFileSize(selectedFile.size)})</span>
                        <button data-testid="clear-selected-file-button" onClick={() => setSelectedFile(null)} className="ml-auto text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100">
                          <X size={14} />
                        </button>
                      </div>
                      {uploadProgress !== null && analyzeMutation.isPending && (
                        <div className="mt-2">
                          <div className="mb-1 flex justify-between text-[10px]">
                            <span>{uploadProgress < 98 ? "Streaming dataset..." : "Profiling rows..."}</span>
                            <span>{uploadProgress}%</span>
                          </div>
                          <div className="h-1.5 w-full overflow-hidden bg-cyan-200 dark:bg-slate-800">
                            <div className="h-full bg-cyan-600 dark:bg-cyan-400" style={{ width: `${uploadProgress}%` }} />
                          </div>
                        </div>
                      )}
                    </div>
                  )}
                </div>

                {/* Drag and Drop Zone */}
                <div
                  data-testid="upload-dropzone"
                  onDragOver={(e) => {
                    e.preventDefault();
                    setIsDragging(true);
                  }}
                  onDragLeave={() => setIsDragging(false)}
                  onDrop={handleDrop}
                  className={`flex min-h-40 flex-col items-center justify-center border border-dashed p-6 text-center transition-colors ${
                    isDragging
                      ? "border-cyan-600 bg-cyan-50 dark:border-cyan-400 dark:bg-cyan-400/10"
                      : "border-slate-300 bg-white/80 hover:border-slate-400 dark:border-slate-700 dark:bg-slate-950/45 dark:hover:border-slate-500"
                  }`}
                >
                  <UploadCloud size={26} className="mb-3 text-cyan-700 dark:text-cyan-300" />
                  <div data-testid="dropzone-title" className="text-sm font-semibold text-slate-800 dark:text-slate-200">
                    Drop dataset file here to profile
                  </div>
                  <div data-testid="dropzone-detail" className="mt-1 font-mono text-[10px] uppercase tracking-[0.12em] text-slate-500">
                    CSV · XLSX · JSON · PARQUET · TXT · R (.R/.RDS/.RDATA) / up to 2 GB
                  </div>
                </div>
              </div>
            </div>

            {/* Built-in Sample Datasets Strip */}
            <div className="mt-5 flex flex-wrap items-center gap-2.5">
              <span data-testid="sample-datasets-label" className="font-mono text-[10px] uppercase tracking-[0.2em] text-slate-500 mr-1">
                Preset Workspaces:
              </span>
              {sampleOptions.map((sample) => (
                <button
                  key={sample.id}
                  data-testid={`sample-${sample.id}-button`}
                  onClick={() => runSample(sample.id)}
                  disabled={analyzeMutation.isPending}
                  className="group flex items-center gap-2 border border-slate-200 bg-white px-3 py-1.5 text-left shadow-2xs transition-colors hover:border-cyan-500 hover:bg-slate-50 disabled:opacity-50 dark:border-slate-800 dark:bg-slate-900/50 dark:hover:border-cyan-400/50 dark:hover:bg-slate-800"
                >
                  <span className="text-xs text-slate-700 dark:text-slate-300 font-semibold">{sample.label}</span>
                  <ChevronRight size={12} className="text-slate-400 dark:text-slate-600 transition-transform group-hover:translate-x-0.5 group-hover:text-cyan-700 dark:group-hover:text-cyan-300" />
                </button>
              ))}
            </div>
          </section>
          )}

          {/* ======================================================== */}
          {/* 2. AUTOMATED PROFILING & HEALTH PULSE */}
          {/* ======================================================== */}
          {activeNav === "profiling" && (
          <section id="profiling" data-testid="profiling-section" className="scroll-mt-24">
            <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
              <div>
                <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
                  <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
                  02 / Automated Data Profiling &amp; Quality Pulse
                </div>
                <h2 data-testid="profiling-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
                  The Health &amp; Readiness Pulse
                </h2>
                <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
                  Automated profile of <strong className="text-slate-900 dark:text-slate-200">{profile.name}</strong> ({profile.rows.toLocaleString()} records, {profile.columns} columns, {profile.memory_str}).
                </p>
              </div>

              <div data-testid="profile-source-badge" className="font-mono text-xs uppercase tracking-wider text-slate-600 border border-slate-200 bg-white px-3 py-1.5 dark:text-slate-400 dark:border-slate-800 dark:bg-slate-900/50">
                {profile.source} · {profile.file_type}
              </div>
            </div>

            {/* 5 Core Metric Scorecards */}
            <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-5">
              <div data-testid="data-quality-score-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
                <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>Data Quality</span>
                  <span className="text-emerald-600 dark:text-emerald-400 font-bold">COMPOSITE</span>
                </div>
                <div className="mt-3 font-heading text-3xl font-extrabold text-emerald-600 dark:text-emerald-400">{profile.data_quality_score}%</div>
                <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">Aggregate Integrity Index</div>
              </div>

              <div data-testid="completeness-score-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
                <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>Completeness</span>
                  <span className="text-cyan-700 dark:text-cyan-300 font-bold">NON-NULL</span>
                </div>
                <div className="mt-3 font-heading text-3xl font-extrabold text-cyan-700 dark:text-cyan-300">{profile.completeness_score}%</div>
                <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">{profile.missing_cells.toLocaleString()} missing cells</div>
              </div>

              <div data-testid="uniqueness-score-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
                <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>Uniqueness</span>
                  <span className="text-indigo-600 dark:text-indigo-300 font-bold">NON-DUPE</span>
                </div>
                <div className="mt-3 font-heading text-3xl font-extrabold text-indigo-600 dark:text-indigo-300">{profile.uniqueness_score}%</div>
                <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">{profile.duplicate_rows} duplicates detected</div>
              </div>

              <div data-testid="consistency-score-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
                <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>Consistency</span>
                  <span className="text-pink-600 dark:text-pink-300 font-bold">OUTLIERS</span>
                </div>
                <div className="mt-3 font-heading text-3xl font-extrabold text-pink-600 dark:text-pink-300">{profile.consistency_score}%</div>
                <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">{profile.anomaly_count} IQR outliers flagged</div>
              </div>

              <div data-testid="readiness-score-card" className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
                <div className="flex justify-between font-mono text-[10px] uppercase tracking-wider text-slate-500 dark:text-slate-400">
                  <span>ML Readiness</span>
                  <span className="text-cyan-600 dark:text-cyan-400 font-bold">TASK PREP</span>
                </div>
                <div className="mt-3 font-heading text-3xl font-extrabold text-cyan-600 dark:text-cyan-400">{profile.readiness_score}%</div>
                <div className="mt-2 text-xs text-slate-500 dark:text-slate-400">{profile.detected_problem_type} Ready</div>
              </div>
            </div>

            {/* Column Schema Profile Grid */}
            <div className="mt-4 border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/55">
              <div className="mb-4 flex items-center justify-between">
                <h3 data-testid="column-profiles-title" className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <Database size={16} className="text-cyan-700 dark:text-cyan-300" />
                  Attribute Profile Breakdown ({profile.columns} Fields Analyzed)
                </h3>
                <div className="flex items-center gap-3 font-mono text-xs text-slate-600 dark:text-slate-400">
                  <span>Numeric: <strong className="text-cyan-700 dark:text-cyan-300">{profile.numeric_columns}</strong></span>
                  <span>•</span>
                  <span>Categorical: <strong className="text-indigo-600 dark:text-indigo-300">{profile.categorical_columns}</strong></span>
                  <span>•</span>
                  <span>Datetime: <strong className="text-pink-600 dark:text-pink-300">{profile.datetime_columns}</strong></span>
                </div>
              </div>

              <div className="overflow-x-auto">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/70 dark:text-slate-400">
                    <tr>
                      <th className="p-3">Field Name</th>
                      <th className="p-3">Detected Dtype</th>
                      <th className="p-3">Missing</th>
                      <th className="p-3">Unique</th>
                      <th className="p-3">Mean / Mode</th>
                      <th className="p-3">Bounds [Min .. Max]</th>
                      <th className="p-3">Sample Values</th>
                    </tr>
                  </thead>
                  <tbody>
                    {profile.column_profiles.map((col, idx) => (
                      <tr key={col.name} data-testid={`col-profile-row-${idx}`} className="border-b border-slate-100 hover:bg-slate-50 dark:border-slate-800/40 dark:hover:bg-slate-800/30">
                        <td className="p-3 font-bold text-slate-900 dark:text-slate-200">{col.name}</td>
                        <td className="p-3">
                          <Badge className={`text-[10px] ${
                            col.dtype === "numeric" ? "border-cyan-600/30 bg-cyan-50 text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300" :
                            col.dtype === "categorical" ? "border-indigo-600/30 bg-indigo-50 text-indigo-800 dark:border-indigo-400/30 dark:bg-indigo-400/10 dark:text-indigo-300" :
                            "border-slate-300 bg-slate-100 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-400"
                          }`}>
                            {col.dtype}
                          </Badge>
                        </td>
                        <td className={`p-3 ${col.missing > 0 ? "text-amber-600 dark:text-amber-400 font-bold" : "text-slate-500 dark:text-slate-400"}`}>
                          {col.missing} ({col.missing_pct}%)
                        </td>
                        <td className="p-3 text-slate-700 dark:text-slate-300">{col.unique.toLocaleString()}</td>
                        <td className="p-3 text-slate-600 dark:text-slate-400">{col.mean !== null ? col.mean.toFixed(2) : "—"}</td>
                        <td className="p-3 text-slate-600 dark:text-slate-400">
                          {col.min_value ? `[${col.min_value} .. ${col.max_value}]` : "—"}
                        </td>
                        <td className="p-3 text-slate-500 text-[11px] truncate max-w-xs">
                          {col.sample_values.join(", ")}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            {/* Raw Data Preview Grid */}
            <div data-testid="data-preview-table" className="mt-4 border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/55">
              <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                <h3 data-testid="preview-title" className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
                  <FileChartColumn size={16} className="text-cyan-700 dark:text-cyan-300" />
                  Raw Data Preview ({effectiveLimit === 0 ? `All ${displayRows.length}` : `Rows ${effectiveOffset + 1}–${effectiveOffset + displayRows.length} of ${totalDatasetRows.toLocaleString()}`})
                </h3>
                <div className="flex flex-wrap items-center gap-2 font-mono text-xs text-slate-500">
                  <span>
                    {loadingFullRows
                      ? "Loading records..."
                      : `${totalDatasetRows.toLocaleString()} rows × ${previewCols.length} columns`}
                  </span>
                  {totalDatasetRows > 100 && (
                    <div className="flex items-center gap-1.5 border-l border-slate-200 pl-2 dark:border-slate-700">
                      <select
                        aria-label="Preview page size"
                        value={effectiveLimit}
                        onChange={(e) => {
                          setPreviewPageSize(Number(e.target.value));
                          setPreviewPage(0);
                        }}
                        className="h-7 border border-slate-300 bg-white px-1.5 text-[11px] text-slate-800 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                      >
                        <option value={100}>100 / page</option>
                        <option value={250}>250 / page</option>
                        <option value={500}>500 / page</option>
                        <option value={1000}>1000 / page</option>
                        {totalDatasetRows <= 2000 && <option value={0}>All ({totalDatasetRows})</option>}
                      </select>
                      {effectiveLimit > 0 && totalPreviewPages > 1 && (
                        <>
                          <Button
                            type="button"
                            size="sm"
                            variant="outline"
                            disabled={previewPage === 0 || loadingFullRows}
                            onClick={() => setPreviewPage((p) => Math.max(0, p - 1))}
                            className="h-7 px-2 text-[11px]"
                          >
                            Prev
                          </Button>
                          <span className="text-[11px]">
                            {previewPage + 1}/{totalPreviewPages}
                          </span>
                          <Button
                            type="button"
                            size="sm"
                            variant="outline"
                            disabled={previewPage + 1 >= totalPreviewPages || loadingFullRows}
                            onClick={() => setPreviewPage((p) => Math.min(totalPreviewPages - 1, p + 1))}
                            className="h-7 px-2 text-[11px]"
                          >
                            Next
                          </Button>
                        </>
                      )}
                    </div>
                  )}
                </div>
              </div>
              <div className="max-h-[520px] overflow-auto border border-slate-100 dark:border-slate-800/60">
                <table className="w-full text-left font-mono text-xs">
                  <thead className="sticky top-0 z-10 border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-400">
                    <tr>
                      <th className="p-3 text-slate-400">#</th>
                      {previewCols.map((c) => (
                        <th key={c} data-testid={`preview-col-${c}`} className="p-3 whitespace-nowrap">{c}</th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {displayRows.map((row, rIdx) => (
                      <tr key={rIdx} data-testid={`preview-row-${rIdx}`} className="border-b border-slate-100 hover:bg-slate-50 dark:border-slate-800/40 dark:hover:bg-slate-800/30">
                        <td className="p-3 text-slate-400">{effectiveOffset + rIdx + 1}</td>
                        {previewCols.map((c) => (
                          <td key={c} data-testid={`preview-cell-${rIdx}-${c}`} className="p-3 text-slate-700 dark:text-slate-300 whitespace-nowrap">
                            {String(row[c] ?? "—")}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          </section>
          )}

          {/* ======================================================== */}
          {/* 3. DATA CLEANING */}
          {/* ======================================================== */}
          {activeNav === "cleaning" && (
          <DataCleaningSection
            profile={profile}
            onCleanApplied={(updatedProfile) => {
              if (updatedProfile) {
                setProfile(updatedProfile);
              }
            }}
          />
          )}

          {/* ======================================================== */}
          {/* 4. STATISTICAL INFERENCE */}
          {/* ======================================================== */}
          {activeNav === "statistics" && (
          <DeferredSection id="statistics" forceMount={Boolean(mountedSections.statistics) || true}>
            <StatisticalSection profile={profile} />
          </DeferredSection>
          )}

          {/* ======================================================== */}
          {/* 5. 50+ VISUALIZATIONS */}
          {/* ======================================================== */}
          {activeNav === "visualizations" && (
          <DeferredSection id="visualizations" forceMount={true}>
            <VisualizationsSection profile={profile} />
          </DeferredSection>
          )}

          {/* ======================================================== */}
          {/* 6. AUTOML BENCHMARK */}
          {/* ======================================================== */}
          {activeNav === "automl" && (
          <DeferredSection id="automl" forceMount={true}>
            <AutoMLSection profile={profile} />
          </DeferredSection>
          )}

          {/* ======================================================== */}
          {/* 7. EXPLAINABLE AI */}
          {/* ======================================================== */}
          {activeNav === "xai" && (
          <DeferredSection id="xai" forceMount={true}>
            <XAISection profile={profile} />
          </DeferredSection>
          )}

          {/* ======================================================== */}
          {/* 8. PYTORCH TABULAR DEEP LEARNING */}
          {/* ======================================================== */}
          {activeNav === "deeplearning" && (
          <DeferredSection id="deeplearning" forceMount={true}>
            <DeepLearningSection profile={profile} />
          </DeferredSection>
          )}

          {/* ======================================================== */}
          {/* 9. COPILOT & STRATEGIC RECOMMENDATIONS */}
          {/* ======================================================== */}
          {activeNav === "copilot" && (
          <DeferredSection id="copilot" forceMount={true}>
            <CopilotSection profile={profile} />
          </DeferredSection>
          )}

          {/* ======================================================== */}
          {/* 10. MLOPS & REAL-TIME */}
          {/* ======================================================== */}
          {activeNav === "mlops" && (
          <DeferredSection id="mlops" forceMount={true}>
            <MLOpsSection profile={profile} />
          </DeferredSection>
          )}
        </main>
      </div>

      {/* Modals */}
      <DataSourcesModal
        isOpen={sourcesModalOpen}
        onClose={() => setSourcesModalOpen(false)}
        onDatasetLoaded={(p) => setProfile(p)}
      />

      <OneClickPipelineModal
        isOpen={pipelineModalOpen}
        datasetId={profile.id}
        datasetName={profile.name}
        isDownloading={downloadingFormat !== null}
        onClose={() => setPipelineModalOpen(false)}
        onComplete={() => toast.success("Autonomous Data Science Pipeline Completed!")}
        onDownloadReport={() => downloadReport("pdf")}
        onDownloadJsonReport={() => downloadReport("json")}
      />
    </div>
  );
}

function DeferredSection({
  id,
  forceMount,
  children,
}: {
  id: string;
  forceMount?: boolean;
  children: ReactNode;
}) {
  const hostRef = useRef<HTMLDivElement>(null);
  const [visible, setVisible] = useState(Boolean(forceMount));

  useEffect(() => {
    if (forceMount) {
      setVisible(true);
    }
  }, [forceMount]);

  useEffect(() => {
    if (visible) return;
    const el = hostRef.current;
    if (!el || typeof IntersectionObserver === "undefined") {
      setVisible(true);
      return;
    }
    const observer = new IntersectionObserver(
      (entries) => {
        if (entries.some((e) => e.isIntersecting)) {
          setVisible(true);
          observer.disconnect();
        }
      },
      { rootMargin: "350px 0px" }
    );
    observer.observe(el);
    return () => observer.disconnect();
  }, [visible]);

  if (visible) {
    return <>{children}</>;
  }

  return (
    <div
      ref={hostRef}
      id={id}
      className="mt-14 min-h-40 scroll-mt-24 border border-slate-200/70 bg-white/60 p-6 font-mono text-xs text-slate-500 dark:border-slate-800/70 dark:bg-slate-900/30 dark:text-slate-400"
    >
      Loading module…
    </div>
  );
}

function CalculatorIcon(props: LucideProps) {
  const { size = 15, ...rest } = props;
  return (
    <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" {...(rest as SVGProps<SVGSVGElement>)}>
      <rect width="16" height="20" x="4" y="2" rx="2" />
      <line x1="8" x2="16" y1="6" y2="6" />
      <line x1="16" x2="16" y1="14" y2="18" />
      <path d="M16 10h.01" />
      <path d="M12 10h.01" />
      <path d="M8 10h.01" />
      <path d="M12 14h.01" />
      <path d="M8 14h.01" />
      <path d="M12 18h.01" />
      <path d="M8 18h.01" />
    </svg>
  );
}
