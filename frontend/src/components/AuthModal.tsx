import { useEffect, useState, type FormEvent } from "react";
import { useMutation, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { CheckCircle2, Eye, EyeOff, KeyRound, LogIn, LogOut, ShieldCheck, UserPlus, X } from "@/lib/lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ApiError, apiDelete, apiPost, apiPut } from "@/lib/api";
import { beginSession, endSession } from "@/lib/session";
import type { AccountSession } from "@/types/analytics";

interface AuthModalProps {
  isOpen: boolean;
  account?: AccountSession;
  onClose: () => void;
}

const PROVIDER_OPTIONS = [
  { id: "auto", label: "Auto-Detect (AIza / sk- / gsk_)" },
  { id: "gemini", label: "Google Gemini" },
  { id: "openai", label: "OpenAI" },
  { id: "groq", label: "Groq" },
  { id: "custom", label: "Custom OpenAI-Compatible" },
];

export function AuthModal({ isOpen, account, onClose }: AuthModalProps) {
  const queryClient = useQueryClient();
  const [mode, setMode] = useState<"login" | "signup">("login");
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [apiKey, setApiKey] = useState("");
  const [apiProvider, setApiProvider] = useState("auto");
  const [apiModel, setApiModel] = useState("");
  const [customBaseUrl, setCustomBaseUrl] = useState("");
  const [showKey, setShowKey] = useState(false);

  useEffect(() => {
    if (isOpen && account?.authenticated) {
      setApiProvider(account.api_provider || "auto");
      setApiModel(account.api_model || "");
      setCustomBaseUrl(account.custom_base_url || "");
      setApiKey("");
    }
  }, [isOpen, account]);

  const extractError = (err: unknown, fallback: string) => {
    if (
      err instanceof ApiError &&
      typeof err.body === "object" &&
      err.body !== null &&
      "detail" in err.body
    ) {
      return String((err as { body: { detail: unknown } }).body.detail);
    }
    return err instanceof Error ? err.message : fallback;
  };

  const authMutation = useMutation({
    mutationFn: async () => {
      if (mode === "signup") {
        return apiPost<AccountSession>("/auth/signup", {
          name: name.trim() || null,
          email: email.trim(),
          password,
          api_key: apiKey.trim() || null,
          api_provider: apiProvider,
          api_model: apiModel.trim() || null,
          custom_base_url: customBaseUrl.trim() || null,
        });
      }
      return apiPost<AccountSession>("/auth/login", {
        email: email.trim(),
        password,
        api_key: apiKey.trim() || null,
        api_provider: apiProvider,
        api_model: apiModel.trim() || null,
        custom_base_url: customBaseUrl.trim() || null,
      });
    },
    onSuccess: (session) => {
      beginSession();
      queryClient.setQueryData(["auth-session"], session);
      setPassword("");
      setApiKey("");
      toast.success(mode === "signup" ? "Account created & signed in!" : "Signed in!", {
        description: session.has_api_key
          ? `Account API key active (${session.api_provider?.toUpperCase()} · ${session.api_key_masked}).`
          : "No API key saved yet — you can add one anytime or use offline mode.",
      });
      onClose();
    },
    onError: (err) => {
      toast.error(mode === "signup" ? "Sign up failed" : "Sign in failed", {
        description: extractError(err, "Check your credentials and try again."),
      });
    },
  });

  const updateKeyMutation = useMutation({
    mutationFn: () =>
      apiPut<AccountSession>("/auth/api-key", {
        api_key: apiKey.trim() || null,
        api_provider: apiProvider,
        api_model: apiModel.trim() || null,
        custom_base_url: customBaseUrl.trim() || null,
      }),
    onSuccess: (session) => {
      queryClient.setQueryData(["auth-session"], session);
      setApiKey("");
      toast.success("Account API key updated!", {
        description: session.has_api_key
          ? `Active key: ${session.api_key_masked} (${session.api_provider?.toUpperCase()})`
          : "Saved key cleared.",
      });
    },
    onError: (err) => {
      toast.error("Could not update API key", { description: extractError(err, "Try again.") });
    },
  });

  const clearKeyMutation = useMutation({
    mutationFn: () => apiDelete<AccountSession>("/auth/api-key"),
    onSuccess: (session) => {
      queryClient.setQueryData(["auth-session"], session);
      toast.info("Saved API key removed from account.");
    },
  });

  if (!isOpen) return null;

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!email.trim() || !password) {
      toast.error("Please enter both email and password.");
      return;
    }
    authMutation.mutate();
  };

  return (
    <div
      data-testid="auth-modal"
      className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/55 p-4 backdrop-blur-md dark:bg-slate-950/85"
    >
      <div className="relative max-h-[92vh] w-full max-w-lg overflow-y-auto border border-cyan-600/35 bg-white p-6 shadow-2xl dark:border-cyan-400/40 dark:bg-[#070d19] sm:p-7">
        <div className="flex items-center justify-between border-b border-slate-200 pb-4 dark:border-slate-800">
          <div className="flex items-center gap-3">
            <div className="grid h-9 w-9 place-items-center border border-cyan-600/30 bg-cyan-50 text-cyan-700 dark:border-cyan-400/30 dark:bg-cyan-400/10 dark:text-cyan-300">
              <KeyRound size={18} />
            </div>
            <div>
              <h2 data-testid="auth-modal-title" className="font-heading text-lg font-bold text-slate-900 dark:text-slate-100">
                {account?.authenticated ? "Account & Copilot API Key" : "Account Sign In / Sign Up"}
              </h2>
              <p className="font-mono text-[11px] text-slate-600 dark:text-slate-400">
                {account?.authenticated
                  ? "Manage your linked LLM key for Dataset Chat Assistant"
                  : "Auto-load your account API key or enter one manually"}
              </p>
            </div>
          </div>
          <button
            type="button"
            data-testid="close-auth-modal-button"
            onClick={onClose}
            className="text-slate-500 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-100"
          >
            <X size={20} />
          </button>
        </div>

        {account?.authenticated ? (
          <div className="mt-5 space-y-5">
            <div className="border border-slate-200 bg-slate-50 p-4 dark:border-slate-800 dark:bg-slate-900/60">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <div className="font-heading text-sm font-bold text-slate-900 dark:text-slate-100">
                    {account.name}
                  </div>
                  <div className="font-mono text-xs text-slate-500">{account.email}</div>
                </div>
                <Badge
                  data-testid="auth-key-status-badge"
                  className={
                    account.has_api_key
                      ? "border-emerald-600/30 bg-emerald-50 font-mono text-[10px] text-emerald-700 dark:border-emerald-400/30 dark:bg-emerald-950/40 dark:text-emerald-300"
                      : "border-amber-600/30 bg-amber-50 font-mono text-[10px] text-amber-700 dark:border-amber-400/30 dark:bg-amber-950/40 dark:text-amber-300"
                  }
                >
                  {account.has_api_key
                    ? `${account.api_provider?.toUpperCase()} · ${account.api_key_masked}`
                    : "No Saved API Key"}
                </Badge>
              </div>
            </div>

            <div className="space-y-3">
              <label className="block font-mono text-[11px] uppercase tracking-wider text-slate-600 dark:text-slate-400">
                Save or Replace Account API Key
              </label>
              <div className="relative">
                <input
                  data-testid="account-api-key-input"
                  type={showKey ? "text" : "password"}
                  value={apiKey}
                  onChange={(e) => setApiKey(e.target.value)}
                  placeholder="Paste Gemini (AIza...), OpenAI (sk-...), or Groq (gsk_...) key"
                  className="w-full border border-slate-300 bg-slate-50 px-3 py-2 pr-10 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200 dark:focus:border-cyan-400"
                />
                <button
                  type="button"
                  onClick={() => setShowKey((prev) => !prev)}
                  className="absolute right-2.5 top-2 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                >
                  {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
                </button>
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                <div>
                  <label className="mb-1 block font-mono text-[10px] uppercase text-slate-500">Provider</label>
                  <select
                    data-testid="account-provider-select"
                    value={apiProvider}
                    onChange={(e) => setApiProvider(e.target.value)}
                    className="h-9 w-full border border-slate-300 bg-slate-50 px-2 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  >
                    {PROVIDER_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                </div>
                <div>
                  <label className="mb-1 block font-mono text-[10px] uppercase text-slate-500">
                    Model (Optional)
                  </label>
                  <input
                    type="text"
                    value={apiModel}
                    onChange={(e) => setApiModel(e.target.value)}
                    placeholder="Auto (e.g. gemini-2.5-flash)"
                    className="h-9 w-full border border-slate-300 bg-slate-50 px-2.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                </div>
              </div>

              {apiProvider === "custom" && (
                <div>
                  <label className="mb-1 block font-mono text-[10px] uppercase text-slate-500">
                    Custom Base URL
                  </label>
                  <input
                    type="text"
                    value={customBaseUrl}
                    onChange={(e) => setCustomBaseUrl(e.target.value)}
                    placeholder="https://openrouter.ai/api/v1"
                    className="h-9 w-full border border-slate-300 bg-slate-50 px-2.5 font-mono text-xs text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                </div>
              )}

              <div className="flex flex-wrap gap-2 pt-1">
                <Button
                  type="button"
                  data-testid="save-account-key-button"
                  onClick={() => updateKeyMutation.mutate()}
                  disabled={updateKeyMutation.isPending || !apiKey.trim()}
                  className="bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
                >
                  <CheckCircle2 size={14} className="mr-1.5" />
                  Save Key to Account
                </Button>
                {account.has_api_key && (
                  <Button
                    type="button"
                    variant="outline"
                    data-testid="clear-account-key-button"
                    onClick={() => clearKeyMutation.mutate()}
                    disabled={clearKeyMutation.isPending}
                  >
                    Remove Key
                  </Button>
                )}
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-slate-200 pt-4 dark:border-slate-800">
              <span className="flex items-center gap-1.5 font-mono text-[10px] text-slate-500">
                <ShieldCheck size={14} className="text-emerald-600 dark:text-emerald-400" />
                Encrypted server-side per account
              </span>
              <Button
                type="button"
                variant="outline"
                data-testid="logout-button"
                onClick={() => void endSession("/")}
                className="border-pink-600/30 text-pink-700 hover:bg-pink-50 dark:border-pink-400/30 dark:text-pink-300 dark:hover:bg-pink-950/30"
              >
                <LogOut size={14} className="mr-1.5" />
                Sign Out
              </Button>
            </div>
          </div>
        ) : (
          <div className="mt-5">
            {/* Mode Switcher */}
            <div className="mb-4 grid grid-cols-2 gap-1.5 border border-slate-200 bg-slate-100 p-1 dark:border-slate-800 dark:bg-slate-950">
              <button
                type="button"
                data-testid="auth-tab-login"
                onClick={() => setMode("login")}
                className={`flex items-center justify-center gap-1.5 py-1.5 font-mono text-xs transition-colors ${
                  mode === "login"
                    ? "bg-white font-bold text-cyan-700 shadow-2xs dark:bg-slate-800 dark:text-cyan-300"
                    : "text-slate-600 dark:text-slate-400"
                }`}
              >
                <LogIn size={13} />
                Sign In
              </button>
              <button
                type="button"
                data-testid="auth-tab-signup"
                onClick={() => setMode("signup")}
                className={`flex items-center justify-center gap-1.5 py-1.5 font-mono text-xs transition-colors ${
                  mode === "signup"
                    ? "bg-white font-bold text-cyan-700 shadow-2xs dark:bg-slate-800 dark:text-cyan-300"
                    : "text-slate-600 dark:text-slate-400"
                }`}
              >
                <UserPlus size={13} />
                Sign Up
              </button>
            </div>

            <form onSubmit={handleSubmit} className="space-y-3">
              {mode === "signup" && (
                <div>
                  <label className="mb-1 block font-mono text-[10px] uppercase text-slate-600 dark:text-slate-400">
                    Full Name
                  </label>
                  <input
                    data-testid="auth-name-input"
                    type="text"
                    value={name}
                    onChange={(e) => setName(e.target.value)}
                    placeholder="Alex Morgan"
                    className="h-9 w-full border border-slate-300 bg-slate-50 px-3 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                </div>
              )}

              <div>
                <label className="mb-1 block font-mono text-[10px] uppercase text-slate-600 dark:text-slate-400">
                  Email Address
                </label>
                <input
                  data-testid="auth-email-input"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="analyst@company.com"
                  className="h-9 w-full border border-slate-300 bg-slate-50 px-3 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                />
              </div>

              <div>
                <label className="mb-1 block font-mono text-[10px] uppercase text-slate-600 dark:text-slate-400">
                  Password (min 6 chars)
                </label>
                <input
                  data-testid="auth-password-input"
                  type="password"
                  required
                  minLength={6}
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="h-9 w-full border border-slate-300 bg-slate-50 px-3 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                />
              </div>

              <div className="border-t border-slate-200 pt-3 dark:border-slate-800">
                <label className="mb-1 block font-mono text-[10px] uppercase text-cyan-700 dark:text-cyan-300">
                  {mode === "signup"
                    ? "LLM API Key (Linked automatically to your account)"
                    : "Manual API Key (Optional — leave blank to auto-load saved key)"}
                </label>
                <div className="relative">
                  <input
                    data-testid="auth-api-key-input"
                    type={showKey ? "text" : "password"}
                    value={apiKey}
                    onChange={(e) => setApiKey(e.target.value)}
                    placeholder="AIza... (Gemini), sk-... (OpenAI), gsk_... (Groq)"
                    className="h-9 w-full border border-slate-300 bg-slate-50 px-3 pr-10 font-mono text-xs text-slate-900 focus:border-cyan-600 focus:outline-none dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                  <button
                    type="button"
                    onClick={() => setShowKey((prev) => !prev)}
                    className="absolute right-2.5 top-2.5 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                  >
                    {showKey ? <EyeOff size={15} /> : <Eye size={15} />}
                  </button>
                </div>

                <div className="mt-2 grid gap-2 sm:grid-cols-2">
                  <select
                    data-testid="auth-provider-select"
                    value={apiProvider}
                    onChange={(e) => setApiProvider(e.target.value)}
                    className="h-8 w-full border border-slate-300 bg-slate-50 px-2 font-mono text-[11px] text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  >
                    {PROVIDER_OPTIONS.map((opt) => (
                      <option key={opt.id} value={opt.id}>
                        {opt.label}
                      </option>
                    ))}
                  </select>
                  <input
                    type="text"
                    value={apiModel}
                    onChange={(e) => setApiModel(e.target.value)}
                    placeholder="Model (auto)"
                    className="h-8 w-full border border-slate-300 bg-slate-50 px-2.5 font-mono text-[11px] text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                </div>
                {apiProvider === "custom" && (
                  <input
                    type="text"
                    value={customBaseUrl}
                    onChange={(e) => setCustomBaseUrl(e.target.value)}
                    placeholder="Custom Base URL (e.g. https://openrouter.ai/api/v1)"
                    className="mt-2 h-8 w-full border border-slate-300 bg-slate-50 px-2.5 font-mono text-[11px] text-slate-900 dark:border-slate-700 dark:bg-slate-950 dark:text-slate-200"
                  />
                )}
              </div>

              <Button
                type="submit"
                data-testid="auth-submit-button"
                disabled={authMutation.isPending}
                className="mt-2 w-full bg-cyan-600 font-bold text-white hover:bg-cyan-700 dark:bg-cyan-400 dark:text-slate-950 dark:hover:bg-cyan-300"
              >
                {authMutation.isPending
                  ? "Authenticating..."
                  : mode === "signup"
                  ? "Create Account & Link API Key"
                  : "Sign In & Load API Key"}
              </Button>
            </form>

            <div className="mt-4 flex items-center justify-between border-t border-slate-200 pt-3 dark:border-slate-800">
              <span className="font-mono text-[10px] text-slate-500">
                No account? Enter a manual key directly inside Chat Assistant.
              </span>
              <button
                type="button"
                data-testid="auth-guest-continue-btn"
                onClick={onClose}
                className="font-mono text-[11px] font-bold text-cyan-700 hover:underline dark:text-cyan-300"
              >
                Continue as Guest
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
