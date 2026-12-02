import { useState } from "react";
import {
  Database,
  FileSpreadsheet,
  Globe,
  HardDrive,
  Image,
  Layers,
  Music,
  Server,
  Sparkles,
  Video,
  X,
} from "@/lib/lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { apiPost } from "@/lib/api";
import type { DatasetProfile } from "@/types/analytics";

interface DataSourcesModalProps {
  isOpen: boolean;
  onClose: () => void;
  onDatasetLoaded: (profile: DatasetProfile) => void;
}

export function DataSourcesModal({ isOpen, onClose, onDatasetLoaded }: DataSourcesModalProps) {
  const [activeTab, setActiveTab] = useState<"tabular" | "remote" | "media" | "samples">("samples");
  const [remoteType, setRemoteType] = useState<"google_sheets" | "rest_api" | "sql" | "mongo">("google_sheets");
  const [remoteUrl, setRemoteUrl] = useState("");
  const [isSubmitting, setIsSubmitting] = useState(false);

  if (!isOpen) return null;

  const handleRemoteConnect = async () => {
    if (!remoteUrl.trim()) {
      toast.error("Please enter a valid URL or connection string.");
      return;
    }
    setIsSubmitting(true);
    try {
      const profile = await apiPost<DatasetProfile>("/datasets/remote-ingest", {
        source_type: remoteType,
        url_or_connection: remoteUrl,
        dataset_name: `Connected ${remoteType.toUpperCase()}`,
      });
      toast.success("Connected & Profiled!", { description: `${profile.rows.toLocaleString()} rows mapped.` });
      onDatasetLoaded(profile);
      onClose();
    } catch {
      toast.error("Connection failed", { description: "Verify URL/endpoint availability and try again." });
    } finally {
      setIsSubmitting(false);
    }
  };

  const loadSample = async (kind: string) => {
    setIsSubmitting(kind as any);
    try {
      const profile = await apiPost<DatasetProfile>(`/datasets/sample/${kind}`);
      toast.success(`${profile.name} Loaded!`, { description: `${profile.rows} records across ${profile.columns} dimensions.` });
      onDatasetLoaded(profile);
      onClose();
    } catch {
      toast.error("Failed to load sample dataset.");
    } finally {
      setIsSubmitting(false);
    }
  };

  return (
    <div data-testid="data-sources-modal" className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/50 p-4 backdrop-blur-md dark:bg-slate-950/80">
      <div className="relative w-full max-w-3xl overflow-hidden border border-slate-200 bg-white p-6 shadow-2xl dark:border-slate-800 dark:bg-[#070d19] sm:p-8">
        <div className="flex items-center justify-between border-b border-slate-200 pb-4 dark:border-slate-800">
          <div className="flex items-center gap-3">
            <div className="grid h-9 w-9 place-items-center border border-cyan-600/30 bg-cyan-50 text-cyan-700 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">
              <Database size={18} />
            </div>
            <div>
              <h2 data-testid="sources-modal-title" className="font-heading text-lg font-bold text-slate-900 dark:text-slate-100">Universal Data Source Connector</h2>
              <p className="font-mono text-xs text-slate-600 dark:text-slate-400">Ingest Structured, Unstructured, Real-time APIs &amp; Multi-Modal Datasets</p>
            </div>
          </div>
          <button data-testid="close-sources-modal-button" onClick={onClose} className="text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100">
            <X size={20} />
          </button>
        </div>

        {/* Tab navigation */}
        <div className="mt-5 flex flex-wrap gap-2 border-b border-slate-200 pb-3 dark:border-slate-800">
          {[
            { id: "samples", label: "Enterprise Samples (8 Domains)", icon: Sparkles },
            { id: "remote", label: "REST APIs & Cloud SQL", icon: Globe },
            { id: "tabular", label: "Flat Files (CSV, Parquet, TXT)", icon: FileSpreadsheet },
            { id: "media", label: "Media & Multimodal", icon: Layers },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                data-testid={`tab-${tab.id}-source`}
                onClick={() => setActiveTab(tab.id as any)}
                className={`flex items-center gap-2 px-3 py-1.5 font-mono text-xs transition-colors ${
                  active
                    ? "border-b-2 border-cyan-600 text-cyan-700 font-bold dark:border-cyan-400 dark:text-cyan-300"
                    : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                }`}
              >
                <Icon size={14} />
                {tab.label}
              </button>
            );
          })}
        </div>

        {/* Content body */}
        <div className="mt-5">
          {activeTab === "samples" && (
            <div className="grid gap-3 sm:grid-cols-2">
              {[
                { id: "healthcare", title: "Healthcare EHR Cohort", desc: "Patient telemetry, biomarkers & readmission risk", badge: "Binary Classification" },
                { id: "financial", title: "Financial Risk & Credit", desc: "Corporate debt, liquidity margins & default flags", badge: "Multi-Class / Regression" },
                { id: "ecommerce", title: "Omnichannel E-Commerce", desc: "Orders, discount yield, channel conversion & churn", badge: "LTV Regression" },
                { id: "sensors", title: "Industrial IoT Telemetry", desc: "Vibration sensors, pressure gradients & anomaly flags", badge: "Anomaly Detection" },
                { id: "timeseries", title: "Retail Demand Forecasting", desc: "Longitudinal sales, seasonality & promo effects", badge: "Time Series" },
                { id: "computervision", title: "Computer Vision Metadata", desc: "Medical scan features, ROI entropy & classification", badge: "Computer Vision" },
                { id: "nlp", title: "NLP Sentiment & Reviews", desc: "Customer feedback, text tokens & sentiment polarities", badge: "Text / NLP" },
                { id: "audio", title: "Acoustic Signal Telemetry", desc: "Vibration frequencies, spectrogram harmonics & noise", badge: "Audio Classification" },
              ].map((sample) => (
                <div
                  key={sample.id}
                  data-testid={`sample-card-${sample.id}`}
                  onClick={() => loadSample(sample.id)}
                  className="group cursor-pointer border border-slate-200 bg-slate-50 p-4 transition-colors hover:border-cyan-500 hover:bg-cyan-50/40 dark:border-slate-800 dark:bg-slate-900/60 dark:hover:border-cyan-400/50 dark:hover:bg-slate-900"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-heading text-sm font-semibold text-slate-900 group-hover:text-cyan-700 dark:text-slate-200 dark:group-hover:text-cyan-300">{sample.title}</span>
                    <Badge className="border-slate-200 bg-white text-[10px] text-cyan-700 dark:border-slate-700 dark:bg-slate-800 dark:text-cyan-300">{sample.badge}</Badge>
                  </div>
                  <p className="mt-1 text-xs text-slate-600 dark:text-slate-400">{sample.desc}</p>
                </div>
              ))}
            </div>
          )}

          {activeTab === "remote" && (
            <div className="space-y-4">
              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {[
                  { id: "google_sheets", label: "Google Sheets", icon: FileSpreadsheet },
                  { id: "rest_api", label: "REST API Endpoint", icon: Globe },
                  { id: "sql", label: "PostgreSQL / MySQL", icon: Server },
                  { id: "mongo", label: "MongoDB Atlas", icon: HardDrive },
                ].map((conn) => {
                  const Icon = conn.icon;
                  const active = remoteType === conn.id;
                  return (
                    <button
                      key={conn.id}
                      data-testid={`remote-type-${conn.id}`}
                      onClick={() => setRemoteType(conn.id as any)}
                      className={`flex flex-col items-center gap-1 border p-3 text-center transition-colors ${
                        active
                          ? "border-cyan-600 bg-cyan-50 text-cyan-900 dark:border-cyan-400 dark:bg-cyan-400/10 dark:text-cyan-200"
                          : "border-slate-200 bg-slate-50 text-slate-600 hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900/40 dark:text-slate-400 dark:hover:border-slate-700"
                      }`}
                    >
                      <Icon size={18} />
                      <span className="font-mono text-xs">{conn.label}</span>
                    </button>
                  );
                })}
              </div>

              <div>
                <label className="block font-mono text-[11px] uppercase tracking-wider text-slate-600 dark:text-slate-400">
                  {remoteType === "google_sheets"
                    ? "Google Sheets Public Link / Export CSV URL"
                    : remoteType === "rest_api"
                    ? "REST API JSON Endpoint (e.g. https://api.endpoint/data)"
                    : remoteType === "sql"
                    ? "SQL Connection URI (postgresql://user:pass@host:5432/dbname)"
                    : "MongoDB Atlas Connection String"}
                </label>
                <input
                  data-testid="remote-url-input"
                  type="text"
                  value={remoteUrl}
                  onChange={(e) => setRemoteUrl(e.target.value)}
                  placeholder={
                    remoteType === "google_sheets"
                      ? "https://docs.google.com/spreadsheets/d/.../edit"
                      : remoteType === "rest_api"
                      ? "https://jsonplaceholder.typicode.com/posts"
                      : "postgresql://postgres:secret@db.prod.internal:5432/analytics"
                  }
                  className="mt-2 w-full border border-slate-300 bg-slate-50 px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:placeholder:text-slate-600 dark:focus:border-cyan-400"
                />
              </div>

              <Button
                data-testid="connect-remote-button"
                onClick={handleRemoteConnect}
                disabled={isSubmitting}
                className="w-full bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
              >
                {isSubmitting ? "Connecting & Profiling Pipeline..." : "Connect Data Source & Run Profile"}
              </Button>
            </div>
          )}

          {activeTab === "tabular" && (
            <div className="space-y-3">
              <p className="text-xs text-slate-600 dark:text-slate-400">
                DataPilot natively parses and streams datasets up to 2 GB across all supported tabular &amp; R formats:
              </p>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {[
                  { ext: ".CSV", desc: "Comma-Separated Values with automatic delimiter sniff & chunk streaming" },
                  { ext: ".XLSX / .XLS", desc: "Microsoft Excel multi-sheet analytical workbooks" },
                  { ext: ".JSON", desc: "Hierarchical or record-oriented document arrays & NDJSON" },
                  { ext: ".PARQUET", desc: "High-performance columnar compressed binary storage" },
                  { ext: ".TXT / .TSV", desc: "Tab-delimited or plain text records" },
                  { ext: ".R / .RDS / .RDATA", desc: "R DataFrames, serialized RDS/RData & data.frame scripts" },
                ].map((item) => (
                  <div key={item.ext} className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-900/50">
                    <span className="font-mono text-xs font-bold text-cyan-700 dark:text-cyan-300">{item.ext}</span>
                    <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">{item.desc}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          {activeTab === "media" && (
            <div className="space-y-3">
              <p className="text-xs text-slate-600 dark:text-slate-400">
                Enterprise Multi-Modal Data Ingestion Engine supports unstructured vision, acoustic, and text datasets:
              </p>
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-900/50">
                  <div className="flex items-center gap-2 text-cyan-700 dark:text-cyan-300">
                    <Image size={16} />
                    <span className="font-heading text-xs font-bold">Image Datasets</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">Supports image feature extraction, tabular metadata profiling, and neural embeddings.</p>
                </div>
                <div className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-900/50">
                  <div className="flex items-center gap-2 text-pink-600 dark:text-pink-300">
                    <Music size={16} />
                    <span className="font-heading text-xs font-bold">Audio Datasets</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">Acoustic vibration, spectrogram harmonics, zero-crossing rate analysis.</p>
                </div>
                <div className="border border-slate-200 bg-slate-50 p-3 dark:border-slate-800 dark:bg-slate-900/50">
                  <div className="flex items-center gap-2 text-indigo-600 dark:text-indigo-300">
                    <Video size={16} />
                    <span className="font-heading text-xs font-bold">Video Datasets</span>
                  </div>
                  <p className="mt-1 text-[11px] text-slate-600 dark:text-slate-400">Keyframe extraction, temporal flow, optical anomaly telemetry.</p>
                </div>
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

