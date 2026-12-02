import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { Calculator, CheckCircle2, Layers2, Sigma, XCircle } from "@/lib/lucide-react";
import { Badge } from "@/components/ui/badge";
import { apiGet } from "@/lib/api";
import type { DatasetProfile, DescriptiveStats, HypothesisTestResult } from "@/types/analytics";

interface StatisticalSectionProps {
  profile: DatasetProfile;
}

export function StatisticalSection({ profile }: StatisticalSectionProps) {
  const [activeCorrType, setActiveCorrType] = useState<"pearson" | "spearman" | "kendall">("pearson");

  const { data: statsData, isLoading } = useQuery({
    queryKey: ["statistical-suite", profile.id],
    queryFn: () =>
      apiGet<{
        descriptive_statistics: DescriptiveStats[];
        hypothesis_tests: HypothesisTestResult[];
      }>(`/clean/stats?dataset_id=${profile.id}`),
    enabled: Boolean(profile.id),
  });

  const matrix =
    activeCorrType === "pearson"
      ? profile.pearson_matrix
      : activeCorrType === "spearman"
      ? profile.spearman_matrix
      : profile.kendall_matrix;

  const corrCols = profile.correlation_columns || [];

  return (
    <section id="statistics" data-testid="statistics-section" className="mt-14 scroll-mt-24">
      <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
        <div>
          <div className="mb-2 flex items-center gap-2 font-mono text-[10px] uppercase tracking-[0.2em] text-cyan-700 dark:text-cyan-300">
            <span className="h-1.5 w-1.5 rounded-full bg-cyan-600 dark:bg-cyan-300 dark:shadow-[0_0_8px_#00f2fe]" />
            04 / Rigorous Statistical Inference
          </div>
          <h2 data-testid="statistics-title" className="font-heading text-2xl font-bold tracking-tight text-slate-900 dark:text-slate-50">
            Descriptive Stats, Hypothesis Tests &amp; Correlation
          </h2>
          <p className="mt-1 text-sm text-slate-600 dark:text-slate-400">
            Parametric and non-parametric significance testing, moment analysis (skewness &amp; kurtosis), and multi-method correlation matrices.
          </p>
        </div>
      </div>

      {/* Hypothesis Testing Cards */}
      <div className="mb-6">
        <div className="mb-3 flex items-center justify-between">
          <h3 data-testid="hypothesis-tests-title" className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
            <Sigma size={16} className="text-cyan-700 dark:text-cyan-300" />
            Hypothesis Testing Suite (T-Test, ANOVA, Chi-Square, Mann-Whitney U)
          </h3>
          <span className="font-mono text-xs text-slate-500">Significance Level alpha = 0.05</span>
        </div>

        {isLoading ? (
          <div className="border border-slate-200 bg-white p-6 text-center text-xs text-slate-500 font-mono dark:border-slate-800 dark:bg-slate-900/40">
            Running statistical hypothesis tests...
          </div>
        ) : statsData && statsData.hypothesis_tests.length > 0 ? (
          <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
            {statsData.hypothesis_tests.map((test, index) => (
              <div
                key={index}
                data-testid={`hypothesis-card-${index}`}
                className="border border-slate-200 bg-white p-4 shadow-2xs transition-colors hover:border-slate-300 dark:border-slate-800 dark:bg-slate-900/60 dark:hover:border-slate-700"
              >
                <div className="flex items-start justify-between">
                  <Badge
                    className={`text-[10px] ${
                      test.is_significant
                        ? "border-emerald-600/30 bg-emerald-50 text-emerald-700 dark:border-emerald-500/40 dark:bg-emerald-950/40 dark:text-emerald-300"
                        : "border-slate-200 bg-slate-100 text-slate-600 dark:border-slate-700 dark:bg-slate-800 dark:text-slate-400"
                    }`}
                  >
                    {test.test_type}
                  </Badge>
                  {test.is_significant ? (
                    <CheckCircle2 size={15} className="text-emerald-600 dark:text-emerald-400" />
                  ) : (
                    <XCircle size={15} className="text-slate-400 dark:text-slate-500" />
                  )}
                </div>
                <div className="mt-3 font-heading text-xs font-semibold text-slate-900 dark:text-slate-200 line-clamp-1">{test.name}</div>
                <div className="mt-2 flex items-center justify-between border-t border-slate-100 pt-2 font-mono text-[11px] dark:border-slate-800">
                  <span className="text-slate-500 dark:text-slate-400">Stat: {test.statistic.toFixed(2)}</span>
                  <span className={`font-bold ${test.is_significant ? "text-cyan-700 dark:text-cyan-300" : "text-slate-600 dark:text-slate-400"}`}>
                    p = {test.p_value.toFixed(4)}
                  </span>
                </div>
                <p className="mt-2 text-[11px] leading-relaxed text-slate-600 dark:text-slate-400 line-clamp-2">{test.conclusion}</p>
              </div>
            ))}
          </div>
        ) : (
          <div className="border border-slate-200 bg-white p-4 text-xs text-slate-500 font-mono dark:border-slate-800 dark:bg-slate-900/40">
            Requires at least 1 numeric and 1 categorical field for hypothesis divergence testing.
          </div>
        )}
      </div>

      {/* Correlation Matrices Heatmap */}
      <div className="mb-6 border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/55">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3 dark:border-slate-800">
          <div>
            <h3 data-testid="correlation-heatmap-title" className="font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
              <Calculator size={16} className="text-cyan-700 dark:text-cyan-300" />
              Multi-Method Correlation Heatmap
            </h3>
            <p className="font-mono text-xs text-slate-500">Compare linear, monotonic rank, and ordinal tau associations</p>
          </div>
          <div className="flex gap-1.5 border border-slate-200 bg-slate-100 p-1 dark:border-slate-800 dark:bg-slate-950">
            {[
              { id: "pearson", label: "Pearson (Linear r)" },
              { id: "spearman", label: "Spearman (Rank rho)" },
              { id: "kendall", label: "Kendall (Tau tau)" },
            ].map((btn) => (
              <button
                key={btn.id}
                data-testid={`corr-tab-${btn.id}`}
                onClick={() => setActiveCorrType(btn.id as "pearson" | "spearman" | "kendall")}
                className={`px-3 py-1 font-mono text-xs transition-colors ${
                  activeCorrType === btn.id
                    ? "bg-cyan-600 text-white font-bold dark:bg-cyan-400 dark:text-slate-950"
                    : "text-slate-600 hover:text-slate-900 dark:text-slate-400 dark:hover:text-slate-200"
                }`}
              >
                {btn.label}
              </button>
            ))}
          </div>
        </div>

        {corrCols.length >= 2 && matrix.length > 0 ? (
          <div className="overflow-x-auto">
            <table className="w-full text-center font-mono text-xs">
              <thead>
                <tr>
                  <th className="p-2 text-left text-slate-500">Feature</th>
                  {corrCols.map((c) => (
                    <th key={c} className="p-2 text-slate-600 dark:text-slate-400">{c}</th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {corrCols.map((rowCol, rIdx) => (
                  <tr key={rowCol} className="border-t border-slate-100 dark:border-slate-800/60">
                    <td className="p-2 text-left font-bold text-slate-800 dark:text-slate-300">{rowCol}</td>
                    {corrCols.map((_, cIdx) => {
                      const val = matrix[rIdx]?.[cIdx] ?? 0;
                      const isDiag = rIdx === cIdx;
                      let bg = "bg-slate-50 text-slate-500 dark:bg-slate-950/40 dark:text-slate-400";
                      if (!isDiag) {
                        if (val > 0.6) bg = "bg-cyan-100 text-cyan-900 font-bold dark:bg-cyan-400/30 dark:text-cyan-200";
                        else if (val > 0.3) bg = "bg-cyan-50 text-cyan-800 dark:bg-cyan-400/15 dark:text-cyan-300";
                        else if (val < -0.3) bg = "bg-pink-100 text-pink-800 dark:bg-pink-400/20 dark:text-pink-300";
                      } else {
                        bg = "bg-slate-200 text-slate-900 dark:bg-slate-800 dark:text-slate-200";
                      }
                      return (
                        <td
                          key={cIdx}
                          data-testid={`corr-cell-${rIdx}-${cIdx}`}
                          className={`p-2 font-mono transition-colors ${bg}`}
                        >
                          {val.toFixed(2)}
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="p-6 text-center font-mono text-xs text-slate-500">
            Correlation analysis requires at least 2 continuous numeric attributes.
          </div>
        )}
      </div>

      {/* Descriptive Statistics Table */}
      <div className="border border-slate-200 bg-white p-5 shadow-2xs dark:border-slate-800 dark:bg-slate-900/55">
        <h3 data-testid="descriptive-stats-title" className="mb-4 font-heading text-base font-semibold text-slate-900 dark:text-slate-100 flex items-center gap-2">
          <Layers2 size={16} className="text-cyan-700 dark:text-cyan-300" />
          Full Descriptive Distribution Metrics &amp; Higher-Order Moments
        </h3>
        <div className="overflow-x-auto">
          <table className="w-full text-left font-mono text-xs">
            <thead className="border-b border-slate-200 bg-slate-50 text-slate-600 dark:border-slate-800 dark:bg-slate-950/60 dark:text-slate-400">
              <tr>
                <th className="p-3">Column</th>
                <th className="p-3">Count</th>
                <th className="p-3">Mean</th>
                <th className="p-3">Median</th>
                <th className="p-3">Std Dev</th>
                <th className="p-3">Variance</th>
                <th className="p-3">Skewness</th>
                <th className="p-3">Kurtosis</th>
                <th className="p-3">Range [Min .. Max]</th>
              </tr>
            </thead>
            <tbody>
              {statsData?.descriptive_statistics.map((s, idx) => (
                <tr
                  key={s.column}
                  data-testid={`desc-stat-row-${idx}`}
                  className="border-b border-slate-100 hover:bg-slate-50 dark:border-slate-800/40 dark:hover:bg-slate-800/30"
                >
                  <td className="p-3 font-bold text-cyan-800 dark:text-cyan-200">{s.column}</td>
                  <td className="p-3 text-slate-600 dark:text-slate-400">{s.count.toLocaleString()}</td>
                  <td className="p-3 text-slate-800 dark:text-slate-200">{s.mean.toLocaleString()}</td>
                  <td className="p-3 text-slate-800 dark:text-slate-200">{s.median.toLocaleString()}</td>
                  <td className="p-3 text-slate-600 dark:text-slate-400">{s.std_dev.toLocaleString()}</td>
                  <td className="p-3 text-slate-600 dark:text-slate-400">{s.variance.toLocaleString()}</td>
                  <td className={`p-3 font-bold ${Math.abs(s.skewness) > 1 ? "text-amber-600 dark:text-amber-300" : "text-emerald-600 dark:text-emerald-400"}`}>
                    {s.skewness.toFixed(3)}
                  </td>
                  <td className="p-3 text-slate-600 dark:text-slate-400">{s.kurtosis.toFixed(3)}</td>
                  <td className="p-3 text-slate-600 dark:text-slate-400">[{s.min_val} .. {s.max_val}]</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

