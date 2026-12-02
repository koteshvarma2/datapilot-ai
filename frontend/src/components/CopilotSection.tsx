import { useEffect, useState } from "react";
import { useQuery, useMutation, useQueryClient } from "@tanstack/react-query";
import {
  Bot,
  CheckCircle2,
  Code2,
  Copy,
  Database,
  Eye,
  EyeOff,
  KeyRound,
  Play,
  Send,
  TrendingUp,
  XCircle,
} from "@/lib/lucide-react";
import { Button } from "@/components/ui/button";
import { Badge } from "@/components/ui/badge";
import { toast } from "sonner";
import { apiGet, apiPost } from "@/lib/api";
import type {
  BusinessInsightItem,
  ChatAssistantResponse,
  CopilotKeyStatusResponse,
  DatasetProfile,
  RunSqlResponse,
  TestApiKeyResponse,
} from "@/types/analytics";

interface CopilotSectionProps {
  profile: DatasetProfile;
}

interface ChatMessageItem {
  role: "user" | "assistant";
  text: string;
  sql?: string | null;
  code?: string | null;
  chart?: unknown;
  providerUsed?: string;
  keySource?: string;
  notice?: string | null;
  sqlResult?: RunSqlResponse | null;
  sqlError?: string | null;
}

const DEFAULT_SUGGESTIONS = [
  "What are the most important features?",
  "Write a SQL query to summarize the top records.",
  "Build an executable Python model for the target column.",
  "Check missing values and correlations in this dataset.",
];

export function CopilotSection({ profile }: CopilotSectionProps) {
  const queryClient = useQueryClient();
  const [inputMessage, setInputMessage] = useState("");
  const [manualApiKey, setManualApiKey] = useState("");
  const [manualProvider, setManualProvider] = useState("auto");
  const [manualModel, setManualModel] = useState("");
  const [showKeyText, setShowKeyText] = useState(false);
  const [keyTestStatus, setKeyTestStatus] = useState<TestApiKeyResponse | null>(null);
  const [detectedModels, setDetectedModels] = useState<string[]>([]);
  const [suggestedQuestions, setSuggestedQuestions] = useState<string[]>(DEFAULT_SUGGESTIONS);
  const [runningSqlIdx, setRunningSqlIdx] = useState<number | null>(null);

  const buildGreeting = (name: string): ChatMessageItem => ({
    role: "assistant",
    text: `Ready on "${name}". Paste and test your Google Gemini or Apify API key above (or query directly using the built-in engine). Ask any question, request SQL queries, or generate executable Python models.`,
  });

  const [messages, setMessages] = useState<ChatMessageItem[]>([buildGreeting(profile.name)]);

  useEffect(() => {
    setMessages([buildGreeting(profile.name)]);
    setSuggestedQuestions(DEFAULT_SUGGESTIONS);
  }, [profile.id, profile.name]);

  const { data: insights, isLoading: loadingInsights } = useQuery({
    queryKey: ["business-insights", profile.id],
    queryFn: () => apiGet<BusinessInsightItem[]>(`/copilot/insights?dataset_id=${profile.id}`),
    enabled: Boolean(profile.id),
  });

  const { data: envKeyStatus } = useQuery({
    queryKey: ["copilot-key-status"],
    queryFn: () => apiGet<CopilotKeyStatusResponse>("/copilot/key-status"),
  });

  const saveKeyMutation = useMutation({
    mutationFn: () =>
      apiPost<CopilotKeyStatusResponse>("/copilot/save-key", {
        api_key: manualApiKey.trim() || null,
        api_provider: manualProvider,
        api_model: manualModel.trim() || null,
      }),
    onSuccess: (res) => {
      queryClient.setQueryData(["copilot-key-status"], res);
      toast.success("API key saved", {
        description: `${res.provider.toUpperCase()} key (${res.masked_key}) is now active.`,
      });
    },
    onError: () => {
      toast.error("Could not save API key.");
    },
  });

  const testKeyMutation = useMutation({
    mutationFn: () =>
      apiPost<TestApiKeyResponse>("/copilot/test-key", {
        api_key: manualApiKey.trim() || null,
        api_provider: manualProvider,
        api_model: manualModel.trim() || null,
      }),
    onSuccess: (res) => {
      setKeyTestStatus(res);
      if (res.available_models && res.available_models.length > 0) {
        setDetectedModels(res.available_models);
      }
      if (res.valid) {
        if (res.model && !manualModel.trim()) {
          setManualModel(res.model);
        }
        if (res.saved_to_env) {
          queryClient.invalidateQueries({ queryKey: ["copilot-key-status"] });
        }
        toast.success(res.saved_to_env ? "API key verified & saved" : "API key verified", {
          description: res.message,
        });
      } else {
        toast.error("API key test failed", { description: res.message });
      }
    },
    onError: () => {
      toast.error("Could not test API key.");
    },
  });

  const chatMutation = useMutation({
    mutationFn: ({ msg, history }: { msg: string; history: Array<{ role: string; content: string }> }) =>
      apiPost<ChatAssistantResponse>("/copilot/chat", {
        message: msg,
        dataset_id: profile.id,
        api_key: manualApiKey.trim() || null,
        api_provider: manualProvider,
        api_model: manualModel.trim() || null,
        history,
      }),
    onSuccess: (data) => {
      const safeReply =
        typeof data?.reply === "string"
          ? data.reply
          : data?.reply != null
            ? JSON.stringify(data.reply)
            : "No response text returned.";
      const safeSql = typeof data?.sql_query === "string" ? data.sql_query : null;
      const safeCode = typeof data?.code_snippet === "string" ? data.code_snippet : null;
      const safeNotice = typeof data?.notice === "string" ? data.notice : null;

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: safeReply,
          sql: safeSql,
          code: safeCode,
          chart: data?.chart_data,
          providerUsed: typeof data?.provider_used === "string" ? data.provider_used : undefined,
          keySource: typeof data?.key_source === "string" ? data.key_source : undefined,
          notice: safeNotice,
        },
      ]);
      if (Array.isArray(data?.suggested_questions) && data.suggested_questions.length > 0) {
        setSuggestedQuestions(data.suggested_questions.map((q) => String(q)));
      }
      if (data?.provider_used === "gemini" || data?.provider_used === "apify") {
        queryClient.invalidateQueries({ queryKey: ["copilot-key-status"] });
      }
    },
    onError: () => toast.error("Copilot could not process query."),
  });

  const handleRunSql = async (idx: number, sqlQuery: string) => {
    setRunningSqlIdx(idx);
    try {
      const result = await apiPost<RunSqlResponse>("/copilot/run-sql", {
        dataset_id: profile.id,
        sql_query: sqlQuery,
      });
      setMessages((prev) =>
        prev.map((m, i) => (i === idx ? { ...m, sqlResult: result, sqlError: null } : m))
      );
      toast.success(`SQL executed (${result.row_count} row${result.row_count === 1 ? "" : "s"})`);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "SQL execution failed.";
      setMessages((prev) =>
        prev.map((m, i) => (i === idx ? { ...m, sqlError: msg, sqlResult: null } : m))
      );
      toast.error("SQL execution failed");
    } finally {
      setRunningSqlIdx(null);
    }
  };

  const handleSendMessage = (msg?: string) => {
    const textToSend = (msg || inputMessage).trim();
    if (!textToSend || chatMutation.isPending) return;
    const history = messages.slice(1).slice(-8).map((m) => ({
      role: m.role,
      content: m.text,
    }));
    setMessages((prev) => [...prev, { role: "user", text: textToSend }]);
    chatMutation.mutate({ msg: textToSend, history });
    if (!msg) setInputMessage("");
  };

  const copyToClipboard = (code: string) => {
    navigator.clipboard.writeText(code);
    toast.success("Snippet copied to clipboard");
  };

  const usingManualKey = Boolean(manualApiKey.trim());

  return (
    <section id="copilot" data-testid="copilot-section" className="mt-14 scroll-mt-24">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            09 / Autonomous Copilot &amp; Strategic AI Recommendations
          </div>
          <h2 data-testid="copilot-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Conversational Dataset Intelligence &amp; Strategic Actions
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Interactive analytical assistant powered by Google Gemini or Apify API keys with live SQL execution and Python ML scripting.
          </p>
        </div>
      </div>

      {/* 8-Domain Strategic Business Insights Cards */}
      <div className="mb-8">
        <div className="mb-4 flex items-center justify-between">
          <h3 data-testid="insights-suite-title" className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <TrendingUp size={16} className="text-cyan-700 dark:text-cyan-300" />
            AI-Generated Strategic Business Insights (8 Key Enterprise Domains)
          </h3>
          <span className="font-mono text-xs text-slate-500">Autonomous Value Discovery</span>
        </div>

        {loadingInsights ? (
          <div className="border border-slate-200 bg-white p-8 text-center font-mono text-xs text-slate-500 dark:border-slate-800 dark:bg-slate-900/40">
            Synthesizing revenue, churn, fraud, and risk opportunities...
          </div>
        ) : (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {(insights || []).map((item, idx) => (
              <div
                key={item.category}
                data-testid={`insight-card-${idx}`}
                className="group border border-slate-200 bg-white p-4 shadow-2xs transition-colors hover:border-cyan-500 dark:border-slate-800 dark:bg-slate-900/60 dark:hover:border-cyan-400/50 dark:hover:bg-slate-900"
              >
                <div className="flex items-start justify-between">
                  <Badge className="border-cyan-600/30 bg-cyan-50 text-[10px] text-cyan-800 font-mono dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">
                    {item.category}
                  </Badge>
                  <span className="font-mono text-[10px] font-bold text-emerald-600 dark:text-emerald-400">
                    Impact: {item.impact_score.toFixed(0)}/100
                  </span>
                </div>
                <h4 className="mt-2.5 font-heading text-xs font-bold text-slate-900 group-hover:text-cyan-700 dark:text-slate-100 dark:group-hover:text-cyan-200">
                  {item.title}
                </h4>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400 line-clamp-3">
                  {item.description}
                </p>
                <div className="mt-3 border-t border-slate-100 pt-2 font-mono text-[10px] text-slate-700 dark:border-slate-800/80 dark:text-slate-300">
                  <span className="text-cyan-700 dark:text-cyan-400 font-bold">Action: </span>
                  <span className="text-slate-600 dark:text-slate-400">{item.suggested_action}</span>
                </div>
              </div>
            ))}
          </div>
        )}
      </div>

      {/* Dataset Chat Assistant Panel */}
      <div data-testid="chat-assistant-panel" className="border border-slate-200 bg-white p-6 shadow-2xs dark:border-slate-800 dark:bg-slate-900/70">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-slate-800">
          <div className="flex items-center gap-3">
            <div className="grid h-9 w-9 place-items-center border border-cyan-600/40 bg-cyan-50 text-cyan-700 dark:border-cyan-400 dark:bg-cyan-400/15 dark:text-cyan-300">
              <Bot size={18} />
            </div>
            <div>
              <h3 className="font-heading text-base font-bold text-slate-900 dark:text-slate-100">Dataset Chat Assistant</h3>
              <p className="font-mono text-xs text-slate-600 dark:text-slate-400">Contextual Q&amp;A, SQL queries &amp; executable Python models</p>
            </div>
          </div>

          {/* Dynamic quick preset questions */}
          <div className="flex flex-wrap gap-1.5">
            {suggestedQuestions.map((q, qIdx) => (
              <button
                key={`${qIdx}-${q}`}
                data-testid={`suggested-q-${q.slice(0, 10).toLowerCase().replace(/\s+/g, "-")}`}
                onClick={() => handleSendMessage(q)}
                className="border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-[10px] text-slate-600 hover:border-cyan-500 hover:text-cyan-700 dark:border-slate-800 dark:bg-slate-950 dark:text-slate-400 dark:hover:border-cyan-400/60 dark:hover:text-cyan-300 transition-colors"
              >
                &ldquo;{q}&rdquo;
              </button>
            ))}
          </div>
        </div>

        {/* Direct API Key Paste & Test Bar (Google Gemini or Apify only) */}
        <div
          data-testid="copilot-api-key-bar"
          className="mb-4 border border-cyan-600/30 bg-cyan-50/40 p-3.5 dark:border-cyan-400/30 dark:bg-cyan-950/15"
        >
          <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
            <div className="flex flex-wrap items-center gap-2 font-mono text-xs">
              <KeyRound size={14} className="text-cyan-700 dark:text-cyan-300" />
              <span className="font-semibold text-slate-800 dark:text-slate-200">
                Paste Google Gemini or Apify API Key
              </span>
              {keyTestStatus ? (
                <Badge
                  data-testid="copilot-key-mode-badge"
                  className={
                    keyTestStatus.valid
                      ? "border-emerald-600/30 bg-emerald-50 text-[10px] text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-950/40 dark:text-emerald-300"
                      : "border-rose-600/30 bg-rose-50 text-[10px] text-rose-700 dark:border-rose-400/30 dark:bg-rose-950/40 dark:text-rose-300"
                  }
                >
                  {keyTestStatus.valid ? (
                    <span className="inline-flex items-center gap-1">
                      <CheckCircle2 size={11} />{" "}
                      {keyTestStatus.saved_to_env ? "Verified & Saved" : "Verified"} (
                      {keyTestStatus.provider.toUpperCase()} · {keyTestStatus.model})
                    </span>
                  ) : (
                    <span className="inline-flex items-center gap-1">
                      <XCircle size={11} /> Test Failed
                    </span>
                  )}
                </Badge>
              ) : usingManualKey ? (
                <Badge
                  data-testid="copilot-key-mode-badge"
                  className="border-cyan-600/30 bg-cyan-50 text-[10px] text-cyan-800 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300"
                >
                  Key Pasted ({manualProvider.toUpperCase()}) — Click Test &amp; Save
                </Badge>
              ) : envKeyStatus?.configured ? (
                <Badge
                  data-testid="copilot-key-mode-badge"
                  className="border-emerald-600/30 bg-emerald-50 text-[10px] text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-950/40 dark:text-emerald-300"
                >
                  <span className="inline-flex items-center gap-1">
                    <CheckCircle2 size={11} /> Saved ({envKeyStatus.provider.toUpperCase()} ·{" "}
                    {envKeyStatus.masked_key})
                  </span>
                </Badge>
              ) : (
                <Badge
                  data-testid="copilot-key-mode-badge"
                  className="border-slate-300 bg-white text-[10px] text-slate-700 dark:border-slate-700 dark:bg-slate-900 dark:text-slate-300"
                >
                  Built-In Engine Active (or Paste Gemini / Apify Key)
                </Badge>
              )}
            </div>
          </div>

          <div className="grid gap-2 sm:grid-cols-[1fr_170px_180px_auto_auto_auto]">
            <div className="relative">
              <input
                data-testid="copilot-manual-key-input"
                type={showKeyText ? "text" : "password"}
                value={manualApiKey}
                onChange={(e) => {
                  setManualApiKey(e.target.value);
                  setKeyTestStatus(null);
                  setDetectedModels([]);
                }}
                placeholder="Paste Google Gemini (AIza...) or Apify (apify_api_...) key"
                className="h-8 w-full border border-slate-300 bg-white px-2.5 pr-9 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              />
              <button
                type="button"
                onClick={() => setShowKeyText((p) => !p)}
                className="absolute right-2 top-2 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
              >
                {showKeyText ? <EyeOff size={14} /> : <Eye size={14} />}
              </button>
            </div>
            <select
              data-testid="copilot-manual-provider-select"
              value={manualProvider}
              onChange={(e) => {
                setManualProvider(e.target.value);
                setKeyTestStatus(null);
              }}
              className="h-8 border border-slate-300 bg-white px-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
            >
              <option value="auto">Auto-Detect (Gemini / Apify)</option>
              <option value="gemini">Google Gemini</option>
              <option value="apify">Apify</option>
            </select>
            {detectedModels.length > 0 && manualProvider !== "apify" ? (
              <select
                data-testid="copilot-manual-model-select"
                value={manualModel}
                onChange={(e) => setManualModel(e.target.value)}
                className="h-8 border border-slate-300 bg-white px-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              >
                {detectedModels.map((m) => (
                  <option key={m} value={m}>
                    {m}
                  </option>
                ))}
              </select>
            ) : (
              <input
                data-testid="copilot-manual-model-input"
                type="text"
                value={manualModel}
                onChange={(e) => setManualModel(e.target.value)}
                placeholder={manualProvider === "apify" ? "Actor (optional)" : "Model (auto-detected on Test)"}
                className="h-8 border border-slate-300 bg-white px-2.5 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
              />
            )}
            <Button
              type="button"
              size="sm"
              data-testid="copilot-test-key-btn"
              onClick={() => testKeyMutation.mutate()}
              disabled={testKeyMutation.isPending}
              className="h-8 bg-cyan-600 font-mono text-xs font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
            >
              {testKeyMutation.isPending ? "Testing..." : "Test & Save"}
            </Button>
            {manualApiKey.trim() && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                data-testid="copilot-save-key-btn"
                onClick={() => saveKeyMutation.mutate()}
                disabled={saveKeyMutation.isPending}
                className="h-8 border-emerald-600/40 font-mono text-xs text-emerald-700 hover:bg-emerald-50 dark:border-emerald-400/40 dark:text-emerald-300 dark:hover:bg-emerald-950/30"
              >
                {saveKeyMutation.isPending ? "Saving..." : "Save"}
              </Button>
            )}
            {manualApiKey && (
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => {
                  setManualApiKey("");
                  setManualModel("");
                  setDetectedModels([]);
                  setKeyTestStatus(null);
                }}
                className="h-8 font-mono text-xs"
              >
                Clear
              </Button>
            )}
          </div>

          {keyTestStatus && (
            <p
              data-testid="copilot-test-key-message"
              className={`mt-2 font-mono text-[11px] ${
                keyTestStatus.valid ? "text-emerald-700 dark:text-emerald-300" : "text-rose-700 dark:text-rose-300"
              }`}
            >
              {keyTestStatus.message}
            </p>
          )}
        </div>

        {/* Message history */}
        <div className="space-y-4 max-h-[500px] overflow-y-auto pr-2">
          {messages.map((m, idx) => (
            <div
              key={idx}
              data-testid={`chat-message-${idx}`}
              className={`flex gap-3 ${m.role === "user" ? "justify-end" : "justify-start"}`}
            >
              {m.role === "assistant" && (
                <div className="grid h-7 w-7 shrink-0 place-items-center rounded bg-cyan-50 text-cyan-700 border border-cyan-600/30 dark:bg-cyan-400/20 dark:text-cyan-300 dark:border-cyan-400/40 text-xs">
                  <Bot size={14} />
                </div>
              )}
              <div
                className={`max-w-2xl rounded p-4 text-xs leading-relaxed ${
                  m.role === "user"
                    ? "border border-cyan-600/35 bg-cyan-50 text-cyan-950 dark:border-cyan-400/40 dark:bg-cyan-950/30 dark:text-cyan-100"
                    : "border border-slate-200 bg-slate-50 text-slate-800 dark:border-slate-800 dark:bg-slate-950/80 dark:text-slate-200"
                }`}
              >
                {m.role === "assistant" && m.providerUsed && (
                  <div className="mb-1.5 flex flex-wrap items-center gap-1.5 font-mono text-[9px] uppercase text-slate-500">
                    <span className="border border-slate-300 bg-white px-1.5 py-0.5 dark:border-slate-700 dark:bg-slate-900">
                      {m.providerUsed} · {m.keySource || "offline"}
                    </span>
                    {m.notice && <span className="text-amber-600 dark:text-amber-400">{m.notice}</span>}
                  </div>
                )}

                <div className="whitespace-pre-line">{m.text}</div>

                {/* Generated SQL query */}
                {m.sql && (
                  <div className="mt-3 border border-slate-200 bg-white p-3 font-mono text-[11px] dark:border-slate-800 dark:bg-slate-900/90">
                    <div className="flex items-center justify-between text-slate-500 pb-1.5 border-b border-slate-200 dark:border-slate-800 mb-2">
                      <span className="flex items-center gap-1.5 text-cyan-700 dark:text-cyan-300">
                        <Database size={13} /> Generated SQL Query
                      </span>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          data-testid={`run-sql-${idx}`}
                          onClick={() => handleRunSql(idx, m.sql!)}
                          disabled={runningSqlIdx === idx}
                          className="inline-flex items-center gap-1 border border-cyan-600/40 bg-cyan-50 px-2 py-0.5 text-[10px] font-semibold text-cyan-700 hover:bg-cyan-100 dark:border-cyan-400/40 dark:bg-cyan-400/10 dark:text-cyan-300 dark:hover:bg-cyan-400/20"
                        >
                          <Play size={10} /> {runningSqlIdx === idx ? "Running..." : "Run SQL"}
                        </button>
                        <button
                          data-testid={`copy-sql-${idx}`}
                          onClick={() => copyToClipboard(m.sql!)}
                          className="text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                        >
                          <Copy size={12} />
                        </button>
                      </div>
                    </div>
                    <pre className="text-slate-800 dark:text-slate-300 overflow-x-auto">{m.sql}</pre>

                    {m.sqlError && (
                      <div className="mt-2 border-t border-rose-200 pt-2 text-[10px] text-rose-600 dark:border-rose-900 dark:text-rose-400">
                        {m.sqlError}
                      </div>
                    )}

                    {m.sqlResult && (
                      <div className="mt-2.5 border-t border-slate-200 pt-2 dark:border-slate-800 overflow-x-auto">
                        <div className="mb-1 text-[10px] text-emerald-700 dark:text-emerald-400">
                          Returned {m.sqlResult.row_count} row(s){m.sqlResult.truncated ? " (showing first 25)" : ""}
                        </div>
                        <table className="w-full text-left text-[10px]">
                          <thead>
                            <tr className="border-b border-slate-200 dark:border-slate-800 text-slate-600 dark:text-slate-400">
                              {m.sqlResult.columns.map((col) => (
                                <th key={col} className="px-2 py-1 font-semibold">
                                  {col}
                                </th>
                              ))}
                            </tr>
                          </thead>
                          <tbody>
                            {m.sqlResult.rows.map((row, rIdx) => (
                              <tr key={rIdx} className="border-b border-slate-100 dark:border-slate-800/60">
                                {m.sqlResult!.columns.map((col) => (
                                  <td key={col} className="px-2 py-1 text-slate-800 dark:text-slate-300">
                                    {String(row[col] ?? "NULL")}
                                  </td>
                                ))}
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}

                {/* Generated Python code snippet */}
                {m.code && (
                  <div className="mt-2 border border-slate-200 bg-white p-3 font-mono text-[11px] dark:border-slate-800 dark:bg-slate-900/90">
                    <div className="flex items-center justify-between text-slate-500 pb-1.5 border-b border-slate-200 dark:border-slate-800 mb-2">
                      <span className="flex items-center gap-1.5 text-indigo-700 dark:text-indigo-300">
                        <Code2 size={13} /> Reproducible Python Code
                      </span>
                      <button
                        data-testid={`copy-code-${idx}`}
                        onClick={() => copyToClipboard(m.code!)}
                        className="text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                      >
                        <Copy size={12} />
                      </button>
                    </div>
                    <pre className="text-slate-800 dark:text-slate-300 overflow-x-auto">{m.code}</pre>
                  </div>
                )}
              </div>
            </div>
          ))}
        </div>

        {/* Chat input box */}
        <div className="mt-4 flex gap-2">
          <input
            data-testid="copilot-chat-input"
            type="text"
            value={inputMessage}
            onChange={(e) => setInputMessage(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter") handleSendMessage();
            }}
            placeholder="Ask anything about the dataset, request SQL queries, or generate Python models..."
            className="flex-1 border border-slate-300 bg-white px-3 py-2 font-mono text-xs text-slate-900 placeholder:text-slate-400 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:placeholder:text-slate-600 dark:focus:border-cyan-400"
          />
          <Button
            data-testid="copilot-send-button"
            onClick={() => handleSendMessage()}
            disabled={chatMutation.isPending || !inputMessage.trim()}
            className="bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
          >
            <Send size={14} className="mr-1.5" /> {chatMutation.isPending ? "Thinking..." : "Send"}
          </Button>
        </div>
      </div>
    </section>
  );
}
