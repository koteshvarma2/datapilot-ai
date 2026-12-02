export function getChartTheme(isDark: boolean) {
  return {
    palette: isDark
      ? ["#22d3ee", "#818cf8", "#f472b6", "#34d399", "#fbbf24", "#a78bfa", "#38bdf8"]
      : ["#0891b2", "#4f46e5", "#db2777", "#059669", "#d97706", "#7c3aed", "#0284c7"],
    gridStroke: isDark ? "#334155" : "#e2e8f0",
    polarStroke: isDark ? "#64748b" : "#94a3b8",
    tickFill: isDark ? "#cbd5e1" : "#334155",
    labelTickFill: isDark ? "#f1f5f9" : "#0f172a",
    primaryAccent: isDark ? "#22d3ee" : "#0891b2",
    secondaryAccent: isDark ? "#818cf8" : "#4f46e5",
    negativeAccent: isDark ? "#f472b6" : "#db2777",
    tooltipProps: {
      contentStyle: {
        backgroundColor: isDark ? "#0f172a" : "#ffffff",
        border: `1px solid ${isDark ? "#475569" : "#cbd5e1"}`,
        borderRadius: "6px",
        color: isDark ? "#f8fafc" : "#0f172a",
        fontSize: 12,
        boxShadow: isDark ? "0 10px 25px rgba(0, 0, 0, 0.55)" : "0 8px 20px rgba(15, 23, 42, 0.12)",
      },
      itemStyle: {
        color: isDark ? "#f8fafc" : "#0f172a",
        fontSize: 12,
      },
      labelStyle: {
        color: isDark ? "#38bdf8" : "#0e7490",
        fontWeight: 700,
        marginBottom: 2,
      },
    },
  };
}

