import { Component, type ErrorInfo, type ReactNode } from "react";
import { Routes, Route } from "react-router-dom";
import { Toaster } from "@/components/ui/sonner";
import Home from "@/pages/Home";

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

class AppErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { hasError: false, message: "" };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { hasError: true, message: error?.message || "Unexpected rendering error" };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error("DataPilot UI Error:", error, info);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen flex items-center justify-center bg-slate-950 text-slate-100 p-6">
          <div className="max-w-md w-full border border-rose-500/40 bg-slate-900 p-6 space-y-3">
            <h2 className="font-mono text-sm font-bold text-rose-400">Dashboard Render Error</h2>
            <p className="font-mono text-xs text-slate-300 break-words">{this.state.message}</p>
            <button
              type="button"
              onClick={() => this.setState({ hasError: false, message: "" })}
              className="border border-cyan-400 bg-cyan-400 px-3 py-1.5 font-mono text-xs font-bold text-slate-950 hover:bg-cyan-300"
            >
              Recover Dashboard
            </button>
          </div>
        </div>
      );
    }
    return this.props.children;
  }
}

export default function App() {
  return (
    <AppErrorBoundary>
      <Routes>
        <Route path="/" element={<Home />} />
      </Routes>
      <Toaster />
    </AppErrorBoundary>
  );
}
