import { AlertCircle, CheckCircle2, Sparkles, X } from "lucide-react";
import { useAppStore } from "../store/useAppStore";

export function ToastHost() {
  const toasts = useAppStore((s) => s.toasts);
  const dismiss = useAppStore((s) => s.dismissToast);

  if (toasts.length === 0) return null;

  return (
    <div className="pointer-events-none fixed bottom-6 right-6 z-50 flex flex-col items-end gap-2">
      {toasts.map((t) => {
        const Icon =
          t.tone === "success" ? CheckCircle2 : t.tone === "error" ? AlertCircle : Sparkles;
        const iconClass =
          t.tone === "success"
            ? "text-[#34C759]"
            : t.tone === "error"
              ? "text-[#FA2D55]"
              : "text-[#007AFF]";

        return (
          <div
            key={t.id}
            className="pointer-events-auto bg-[#1D1D1F] dark:bg-white text-white dark:text-[#1D1D1F] px-4 py-3 rounded-2xl shadow-xl text-xs font-semibold flex items-center gap-2.5 apple-fade max-w-sm"
          >
            <Icon className={`w-4 h-4 shrink-0 ${iconClass}`} />
            <span className="leading-snug break-words">{t.text}</span>
            <button
              type="button"
              onClick={() => dismiss(t.id)}
              className="ml-1 cursor-pointer rounded-full p-0.5 opacity-60 transition hover:opacity-100 shrink-0"
              aria-label="关闭提示"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
}
