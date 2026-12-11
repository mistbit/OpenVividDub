import { ChevronLeft, ChevronRight } from "lucide-react";

interface PaginationProps {
  total: number;
  page: number;
  pageSize: number;
  pageSizeOptions?: number[];
  onPageChange: (page: number) => void;
  onPageSizeChange?: (size: number) => void;
  noun?: string;
  embedded?: boolean;
}

type PageToken = number | "ellipsis-left" | "ellipsis-right";

function buildPageTokens(current: number, totalPages: number): PageToken[] {
  if (totalPages <= 7) {
    return Array.from({ length: totalPages }, (_, idx) => idx + 1);
  }
  if (current <= 4) {
    return [1, 2, 3, 4, 5, "ellipsis-right", totalPages];
  }
  if (current >= totalPages - 3) {
    return [
      1,
      "ellipsis-left",
      totalPages - 4,
      totalPages - 3,
      totalPages - 2,
      totalPages - 1,
      totalPages,
    ];
  }
  return [1, "ellipsis-left", current - 1, current, current + 1, "ellipsis-right", totalPages];
}

export function Pagination({
  total,
  page,
  pageSize,
  pageSizeOptions,
  onPageChange,
  onPageSizeChange,
  noun = "条",
  embedded = true,
}: PaginationProps) {
  const totalPages = Math.max(1, Math.ceil(total / pageSize));
  const safePage = Math.min(Math.max(1, page), totalPages);
  const start = total === 0 ? 0 : (safePage - 1) * pageSize + 1;
  const end = Math.min(safePage * pageSize, total);
  const tokens = buildPageTokens(safePage, totalPages);

  return (
    <div
      className={
        embedded
          ? "px-4 py-3 border-t border-black/[0.05] dark:border-white/[0.06] flex flex-wrap items-center justify-between gap-3 text-xs text-[#6E6E73] dark:text-[#AEAEB2]"
          : "apple-card mt-4 px-4 py-3 rounded-2xl flex flex-wrap items-center justify-between gap-3 text-xs text-[#6E6E73] dark:text-[#AEAEB2]"
      }
    >
      <span className="tabular-nums">
        共 <span className="font-semibold text-[#1D1D1F] dark:text-white">{total}</span> {noun} · 当前{" "}
        <span className="font-semibold text-[#1D1D1F] dark:text-white">
          {start}-{end}
        </span>
      </span>

      <div className="flex flex-wrap items-center gap-2.5">
        {pageSizeOptions && onPageSizeChange && (
          <label className="flex items-center gap-1.5 text-xs text-[#6E6E73] dark:text-[#AEAEB2]">
            <span>每页</span>
            <select
              aria-label="每页显示条数"
              value={pageSize}
              onChange={(e) => onPageSizeChange(Number(e.target.value))}
              className="apple-input px-2 py-1 rounded-lg text-xs font-semibold tabular-nums outline-none cursor-pointer"
            >
              {pageSizeOptions.map((opt) => (
                <option key={opt} value={opt}>
                  {opt} 条
                </option>
              ))}
            </select>
          </label>
        )}

        <div className="flex items-center gap-1">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => onPageChange(safePage - 1)}
            aria-label="上一页"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-black/[0.04] dark:bg-white/[0.08] hover:bg-black/[0.07] dark:hover:bg-white/[0.12] text-[#1D1D1F] dark:text-[#E5E5EA] disabled:opacity-40 cursor-pointer disabled:cursor-default transition"
          >
            <ChevronLeft className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">上一页</span>
          </button>

          <div className="hidden sm:flex items-center gap-1">
            {tokens.map((tok) =>
              typeof tok === "number" ? (
                <button
                  key={tok}
                  type="button"
                  onClick={() => onPageChange(tok)}
                  aria-current={tok === safePage ? "page" : undefined}
                  className={`min-w-7 h-7 px-2 rounded-lg text-xs font-semibold tabular-nums transition cursor-pointer ${
                    tok === safePage
                      ? "bg-[#007AFF] text-white shadow-xs"
                      : "text-[#6E6E73] dark:text-[#AEAEB2] hover:bg-black/[0.05] dark:hover:bg-white/[0.08]"
                  }`}
                >
                  {tok}
                </button>
              ) : (
                <span key={tok} className="px-1 text-xs text-[#86868B] select-none">
                  …
                </span>
              ),
            )}
          </div>

          <span className="px-1.5 tabular-nums sm:hidden">
            {safePage} / {totalPages}
          </span>

          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => onPageChange(safePage + 1)}
            aria-label="下一页"
            className="inline-flex items-center gap-1 px-2.5 py-1 rounded-lg bg-black/[0.04] dark:bg-white/[0.08] hover:bg-black/[0.07] dark:hover:bg-white/[0.12] text-[#1D1D1F] dark:text-[#E5E5EA] disabled:opacity-40 cursor-pointer disabled:cursor-default transition"
          >
            <span className="hidden sm:inline">下一页</span>
            <ChevronRight className="w-3.5 h-3.5" />
          </button>
        </div>
      </div>
    </div>
  );
}
