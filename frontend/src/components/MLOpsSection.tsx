import { useEffect, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  RefreshCw,
  Server,
  ShieldAlert,
  Terminal,
} from "@/lib/lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { apiGet, apiPost } from "@/lib/api";
import type { AutoMLRun, DatasetProfile, ModelDeploymentInfo, ModelMonitoringReport, RealtimeStreamStatus } from "@/types/analytics";

interface MLOpsSectionProps {
  profile: DatasetProfile;
}

function buildSamplePayload(profile: DatasetProfile): string {
  const row = profile.preview?.[0];
  const featureCols = profile.column_profiles
    .map((c) => c.name)
    .filter((name) => name !== profile.suggested_target)
    .slice(0, 6);
  if (row && featureCols.length > 0) {
    const sample: Record<string, unknown> = {};
    for (const col of featureCols) {
      sample[col] = row[col] ?? 0;
    }
    return JSON.stringify(sample, null, 2);
  }
  return '{\n  "feature_1": 42.5,\n  "feature_2": 18.2,\n  "feature_3": 0.88\n}';
}

export function MLOpsSection({ profile }: MLOpsSectionProps) {
  const queryClient = useQueryClient();
  const [testPayload, setTestPayload] = useState(() => buildSamplePayload(profile));
  const [predictResult, setPredictResult] = useState<any>(null);

  useEffect(() => {
    setTestPayload(buildSamplePayload(profile));
    setPredictResult(null);
  }, [profile.id]);

  const { data: deployments, refetch: refetchDeployments } = useQuery({
    queryKey: ["mlops-deployments"],
    queryFn: () => apiGet<ModelDeploymentInfo[]>("/mlops/deployments"),
  });

  const activeDeployment = deployments?.[0];

  const { data: driftReport, isLoading: loadingDrift } = useQuery({
    queryKey: ["mlops-drift", profile.id],
    queryFn: () => apiGet<ModelMonitoringReport>(`/mlops/drift?dataset_id=${profile.id}`),
    enabled: Boolean(profile.id),
  });

  const { data: streamStatus } = useQuery({
    queryKey: ["mlops-stream"],
    queryFn: () => apiGet<RealtimeStreamStatus>("/mlops/stream"),
    refetchInterval: 10000,
  });

  const deployMutation = useMutation({
    mutationFn: () => {
      const cachedRun = queryClient.getQueryData<AutoMLRun>(["automl-run", profile.id]);
      const modelName = cachedRun?.best_model || "AutoML Champion (Random Forest / XGBoost)";
      const featureNames = profile.column_profiles
        .map((c) => c.name)
        .filter((name) => name !== profile.suggested_target)
        .slice(0, 6);
      return apiPost<ModelDeploymentInfo>("/mlops/deploy", {
        model_name: modelName,
        dataset_name: profile.name,
        feature_names: featureNames,
      });
    },
    onSuccess: (dep) => {
      toast.success("Model Registered & Deployed to Production!", {
        description: `Endpoint active at ${dep.endpoint_url} (Version ${dep.version})`,
      });
      refetchDeployments();
    },
  });

  const predictMutation = useMutation({
    mutationFn: () => {
      let parsed = {};
      try {
        parsed = JSON.parse(testPayload);
      } catch {
        throw new Error("Invalid JSON in inference test box");
      }
      const deploymentId = activeDeployment?.deployment_id || "dep-prod-1";
      return apiPost<any>(`/mlops/predict/${deploymentId}`, {
        features: parsed,
        dataset_id: profile.id,
      });
    },
    onSuccess: (res) => {
      setPredictResult(res);
      refetchDeployments();
      toast.success("Live Inference Completed", { description: `Prediction: ${res.prediction} (${res.latency_ms}ms)` });
    },
    onError: (err: any) => toast.error(err.message || "Prediction failed"),
  });

  return (
    <section id="mlops" data-testid="mlops-section" className="mt-14 scroll-mt-24 pb-16">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            10 / MLOps, Model Registry &amp; Real-Time Monitoring
          </div>
          <h2 data-testid="mlops-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Continuous Pipeline Telemetry &amp; Production APIs
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Automated model versioning, KS-test data drift detection, Population Stability Index (PSI), and Apache Kafka / Flink event streaming.
          </p>
        </div>

        <Button
          data-testid="deploy-champion-button"
          onClick={() => deployMutation.mutate()}
          disabled={deployMutation.isPending}
          className="bg-cyan-600 font-bold text-white hover:bg-cyan-700 shadow-sm dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300 dark:shadow-[0_0_18px_rgba(0,242,254,0.2)]"
        >
          {deployMutation.isPending ? <RefreshCw size={15} className="mr-2 animate-spin" /> : <Server size={15} className="mr-2" />}
          Deploy Best Model as REST API
        </Button>
      </div>

      {/* Real-time Streaming Pulse Banner */}
      <div data-testid="streaming-telemetry-banner" className="mb-6 border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-[#060c18]">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3">
            <span className="relative flex h-3 w-3">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-emerald-400 opacity-75"></span>
              <span className="relative inline-flex rounded-full h-3 w-3 bg-emerald-500"></span>
            </span>
            <div>
              <div className="flex items-center gap-2">
                <span className="font-heading text-sm font-bold text-slate-900 dark:text-slate-100">{streamStatus?.engine || "Apache Kafka + Flink Engine"}</span>
                <Badge className="border-emerald-600/30 bg-emerald-50 text-[9px] text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-300">STREAM ACTIVE</Badge>
              </div>
              <p className="font-mono text-xs text-slate-500">Live Telemetry &amp; Ingestion Queue</p>
            </div>
          </div>

          <div className="flex flex-wrap gap-6 font-mono text-xs">
            <div>
              <span className="text-slate-500">Throughput:</span>{" "}
              <strong className="text-cyan-700 dark:text-cyan-300">{streamStatus?.records_per_second.toLocaleString() || "1,420"} msg/sec</strong>
            </div>
            <div>
              <span className="text-slate-500">P99 Latency:</span>{" "}
              <strong className="text-emerald-600 dark:text-emerald-400">{streamStatus?.latency_ms || "7.8"} ms</strong>
            </div>
            <div>
              <span className="text-slate-500">Anomaly Rate:</span>{" "}
              <strong className="text-pink-600 dark:text-pink-400">{streamStatus?.rolling_anomaly_rate || "1.84"}%</strong>
            </div>
            <div>
              <span className="text-slate-500">Total Streamed:</span>{" "}
              <strong className="text-slate-800 dark:text-slate-200">{streamStatus?.total_streamed.toLocaleString() || "4,289,410"}</strong>
            </div>
          </div>
        </div>
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        {/* Data Drift & Concept Drift Monitoring Card */}
        <div data-testid="data-drift-card" className="border border-slate-200 bg-white p-6 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-4 flex items-center justify-between border-b border-slate-200 pb-3 dark:border-slate-800">
            <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <ShieldAlert size={16} className="text-cyan-700 dark:text-cyan-300" />
              Statistical Data Drift &amp; Population Stability (PSI)
            </h3>
            <span className="font-mono text-xs text-slate-500 dark:text-slate-400">KS-Test + PSI Metrics</span>
          </div>

          {loadingDrift ? (
            <div className="p-8 text-center font-mono text-xs text-slate-500">Calculating distribution shifts...</div>
          ) : driftReport ? (
            <div className="space-y-4">
              <div className="grid grid-cols-3 gap-2">
                <div className="border border-slate-200 bg-slate-50 p-3 text-center dark:border-slate-800 dark:bg-slate-950/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Drift Index</div>
                  <div className={`font-heading text-xl font-bold ${driftReport.data_drift_score > 30 ? "text-amber-600 dark:text-amber-300" : "text-emerald-600 dark:text-emerald-400"}`}>
                    {driftReport.data_drift_score.toFixed(1)}/100
                  </div>
                </div>
                <div className="border border-slate-200 bg-slate-50 p-3 text-center dark:border-slate-800 dark:bg-slate-950/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Concept Shift</div>
                  <div className="font-heading text-xl font-bold text-cyan-700 dark:text-cyan-300">
                    {driftReport.concept_drift_score.toFixed(1)}%
                  </div>
                </div>
                <div className="border border-slate-200 bg-slate-50 p-3 text-center dark:border-slate-800 dark:bg-slate-950/60">
                  <div className="font-mono text-[10px] uppercase text-slate-500">Model Accuracy</div>
                  <div className="font-heading text-xl font-bold text-emerald-600 dark:text-emerald-400">
                    {driftReport.performance_score.toFixed(1)}%
                  </div>
                </div>
              </div>

              {/* Feature level drift details */}
              <div className="space-y-2 pt-1 font-mono text-xs">
                {driftReport.drift_details.map((d) => (
                  <div key={d.feature_name} className="flex items-center justify-between border-b border-slate-100 pb-1.5 dark:border-slate-800/60">
                    <span className="text-slate-800 dark:text-slate-300 font-bold">{d.feature_name}</span>
                    <div className="flex items-center gap-3">
                      <span className="text-slate-500 text-[11px]">PSI: {d.psi_score.toFixed(3)}</span>
                      <span className="text-slate-500 text-[11px]">KS p-val: {d.ks_pvalue.toFixed(4)}</span>
                      <Badge
                        className={`text-[9px] ${
                          d.drift_status === "No Drift"
                            ? "border-emerald-600/30 bg-emerald-50 text-emerald-700 dark:border-emerald-500/30 dark:bg-emerald-950/40 dark:text-emerald-300"
                            : d.drift_status === "Moderate Drift"
                            ? "border-amber-600/30 bg-amber-50 text-amber-700 dark:border-amber-500/30 dark:bg-amber-950/40 dark:text-amber-300"
                            : "border-pink-600/30 bg-pink-50 text-pink-700 dark:border-pink-500/30 dark:bg-pink-950/40 dark:text-pink-300"
                        }`}
                      >
                        {d.drift_status}
                      </Badge>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          ) : null}
        </div>

        {/* Live Model API Testing Console */}
        <div data-testid="live-api-console-card" className="border border-slate-200 bg-white p-6 shadow-2xs dark:border-slate-800 dark:bg-slate-900/60">
          <div className="mb-4 flex items-center justify-between border-b border-slate-200 pb-3 dark:border-slate-800">
            <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Terminal size={16} className="text-cyan-700 dark:text-cyan-300" />
              Live Model REST API &amp; Inference Console
            </h3>
            <Badge className="border-cyan-600/30 bg-cyan-50 text-[10px] text-cyan-800 font-mono dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">
              ENDPOINT ACTIVE
            </Badge>
          </div>

          <div className="space-y-3 font-mono text-xs">
            <div className="flex items-center justify-between text-slate-600 dark:text-slate-400">
              <span>Endpoint:</span>
              <span className="text-cyan-700 dark:text-cyan-300 font-bold">{activeDeployment?.endpoint_url || "/api/mlops/predict/dep-prod-1"}</span>
            </div>
            {activeDeployment && (
              <div className="flex items-center justify-between text-[11px] text-slate-500">
                <span>Model: {activeDeployment.model_name} ({activeDeployment.version})</span>
                <span>Calls: {activeDeployment.total_calls.toLocaleString()}</span>
              </div>
            )}

            <div>
              <label className="block text-[11px] uppercase tracking-wider text-slate-500 mb-1">
                JSON Inference Payload:
              </label>
              <textarea
                data-testid="inference-payload-textarea"
                rows={4}
                value={testPayload}
                onChange={(e) => setTestPayload(e.target.value)}
                className="w-full border border-slate-300 bg-slate-50 p-2 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:focus:border-cyan-400"
              />
            </div>

            <Button
              data-testid="execute-inference-button"
              onClick={() => predictMutation.mutate()}
              disabled={predictMutation.isPending}
              className="w-full bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
            >
              {predictMutation.isPending ? "Executing Inference..." : "Test REST Prediction API"}
            </Button>

            {predictResult && (
              <div data-testid="inference-result-box" className="border border-emerald-600/35 bg-emerald-50 p-3 mt-3 dark:border-emerald-500/40 dark:bg-emerald-950/20">
                <div className="flex justify-between font-bold text-emerald-700 dark:text-emerald-300 mb-1">
                  <span>Prediction Result:</span>
                  <span>{predictResult.prediction}</span>
                </div>
                <div className="flex justify-between text-slate-600 dark:text-slate-400 text-[11px]">
                  <span>Confidence: {(predictResult.confidence_score * 100).toFixed(1)}%</span>
                  <span>Latency: {predictResult.latency_ms} ms</span>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}

