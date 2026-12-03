import { ChevronLeft, ChevronRight } from "lucide-react";

interface PaginationBarProps {
  totalItems: number;
  page: number;
  pageSize: number;
  pageSizeOptions: number[];
  onPageChange: (page: number) => void;
  onPageSizeChange: (size: number) => void;
  itemLabel?: string;
}

type PageToken = number | "ellipsis-left" | "ellipsis-right";

function buildPageTokens(current: number, total: number): PageToken[] {
  if (total <= 7) {
    return Array.from({ length: total }, (_, idx) => idx + 1);
  }
  if (current <= 4) {
    return [1, 2, 3, 4, 5, "ellipsis-right", total];
  }
  if (current >= total - 3) {
    return [1, "ellipsis-left", total - 4, total - 3, total - 2, total - 1, total];
  }
  return [1, "ellipsis-left", current - 1, current, current + 1, "ellipsis-right", total];
}

export function PaginationBar({
  totalItems,
  page,
  pageSize,
  pageSizeOptions,
  onPageChange,
  onPageSizeChange,
  itemLabel = "个项目",
}: PaginationBarProps) {
  const totalPages = Math.max(1, Math.ceil(totalItems / pageSize));
  const safePage = Math.min(Math.max(1, page), totalPages);
  const start = totalItems === 0 ? 0 : (safePage - 1) * pageSize + 1;
  const end = Math.min(totalItems, safePage * pageSize);
  const tokens = buildPageTokens(safePage, totalPages);

  return (
    <div className="apple-card mt-4 flex flex-col items-center justify-between gap-3 rounded-[16px] px-4 py-2.5 sm:flex-row">
      {/* Range summary */}
      <div
        className="tabular-nums text-[12.5px]"
        style={{ color: "var(--text-secondary)" }}
      >
        显示第{" "}
        <span className="font-medium" style={{ color: "var(--text-primary)" }}>
          {start}–{end}
        </span>{" "}
        项，共{" "}
        <span className="font-medium" style={{ color: "var(--text-primary)" }}>
          {totalItems}
        </span>{" "}
        {itemLabel}
      </div>

      {/* Controls */}
      <div className="flex flex-wrap items-center justify-center gap-3">
        {/* Page size selector */}
        <label
          className="flex items-center gap-1.5 text-[12.5px]"
          style={{ color: "var(--text-secondary)" }}
        >
          <span>每页</span>
          <select
            aria-label="每页显示条数"
            value={pageSize}
            onChange={(e) => onPageSizeChange(Number(e.target.value))}
            className="apple-input tabular-nums cursor-pointer rounded-lg px-2 py-1 text-[12.5px] font-medium"
          >
            {pageSizeOptions.map((opt) => (
              <option key={opt} value={opt}>
                {opt} 条
              </option>
            ))}
          </select>
        </label>

        <div
          className="hidden h-4 w-px sm:block"
          style={{ background: "var(--border-subtle)" }}
        />

        {/* Page navigation */}
        <nav aria-label="分页导航" className="flex items-center gap-1">
          <button
            type="button"
            disabled={safePage <= 1}
            onClick={() => onPageChange(safePage - 1)}
            aria-label="上一页"
            title="上一页"
            className="apple-page-btn flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg disabled:cursor-not-allowed disabled:opacity-35"
          >
            <ChevronLeft className="h-4 w-4" strokeWidth={2} />
          </button>

          {/* Numbered pages (sm+) */}
          <div className="hidden items-center gap-1 sm:flex">
            {tokens.map((tok) =>
              typeof tok === "number" ? (
                <button
                  key={tok}
                  type="button"
                  onClick={() => onPageChange(tok)}
                  aria-current={tok === safePage ? "page" : undefined}
                  className={`tabular-nums flex h-8 min-w-8 cursor-pointer items-center justify-center rounded-lg px-2 text-[12.5px] font-medium transition ${
                    tok === safePage ? "text-white" : "apple-page-btn"
                  }`}
                  style={
                    tok === safePage
                      ? {
                          background: "var(--accent)",
                          boxShadow: "0 1px 4px rgba(0, 113, 227, 0.28)",
                        }
                      : undefined
                  }
                >
                  {tok}
                </button>
              ) : (
                <span
                  key={tok}
                  className="flex h-8 w-6 items-center justify-center text-[12px] select-none"
                  style={{ color: "var(--text-tertiary)" }}
                >
                  …
                </span>
              ),
            )}
          </div>

          {/* Compact page indicator on mobile */}
          <span
            className="tabular-nums px-2 text-[12.5px] font-medium sm:hidden"
            style={{ color: "var(--text-secondary)" }}
          >
            {safePage} / {totalPages}
          </span>

          <button
            type="button"
            disabled={safePage >= totalPages}
            onClick={() => onPageChange(safePage + 1)}
            aria-label="下一页"
            title="下一页"
            className="apple-page-btn flex h-8 w-8 cursor-pointer items-center justify-center rounded-lg disabled:cursor-not-allowed disabled:opacity-35"
          >
            <ChevronRight className="h-4 w-4" strokeWidth={2} />
          </button>
        </nav>
      </div>
    </div>
  );
}
