import { AlertCircle, CheckCircle2, Info, X } from "lucide-react";
import { useAppStore } from "../store/useAppStore";

export function ToastHost() {
  const toasts = useAppStore((s) => s.toasts);
  const dismiss = useAppStore((s) => s.dismissToast);

  if (toasts.length === 0) return null;

  return (
    <div className="pointer-events-none fixed top-16 left-1/2 z-50 flex -translate-x-1/2 flex-col items-center gap-2">
      {toasts.map((t) => {
        const Icon =
          t.tone === "success" ? CheckCircle2 : t.tone === "error" ? AlertCircle : Info;
        const iconColor =
          t.tone === "success"
            ? "var(--success)"
            : t.tone === "error"
              ? "var(--danger)"
              : "var(--accent)";
        return (
          <div
            key={t.id}
            className="glass-bar pointer-events-auto flex items-center gap-2.5 rounded-full px-4 py-2 text-[13px] font-medium"
            style={{
              border: "1px solid var(--border-strong)",
              boxShadow: "var(--shadow-card-hover)",
              color: "var(--text-primary)",
            }}
          >
            <Icon className="h-4 w-4 shrink-0" strokeWidth={2} style={{ color: iconColor }} />
            <span>{t.text}</span>
            <button
              type="button"
              onClick={() => dismiss(t.id)}
              className="ml-1 cursor-pointer rounded-full p-0.5 opacity-60 transition hover:opacity-100"
              aria-label="关闭提示"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
