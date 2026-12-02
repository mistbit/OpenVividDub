import type { ReactNode } from "react";

export interface SegmentOption<T extends string> {
  value: T;
  label: string;
  icon?: ReactNode;
  badge?: string | number;
  disabled?: boolean;
}

interface SegmentedControlProps<T extends string> {
  options: SegmentOption<T>[];
  value: T;
  onChange: (value: T) => void;
  size?: "sm" | "md";
  fullWidth?: boolean;
  className?: string;
}

export function SegmentedControl<T extends string>({
  options,
  value,
  onChange,
  size = "md",
  fullWidth = false,
  className = "",
}: SegmentedControlProps<T>) {
  return (
    <div
      role="tablist"
      className={`inline-flex items-center rounded-full p-0.5 ${fullWidth ? "w-full" : ""} ${className}`}
      style={{
        background: "var(--bg-subtle)",
        border: "1px solid var(--border-subtle)",
      }}
    >
      {options.map((opt) => {
        const active = opt.value === value;
        return (
          <button
            key={opt.value}
            type="button"
            role="tab"
            aria-selected={active}
            disabled={opt.disabled}
            onClick={() => !opt.disabled && onChange(opt.value)}
            className={`relative flex items-center justify-center gap-1.5 rounded-full font-medium transition-all duration-150 select-none ${
              fullWidth ? "flex-1" : ""
            } ${size === "sm" ? "px-3 py-1 text-xs" : "px-3.5 py-1.5 text-[13px]"} ${
              opt.disabled ? "cursor-not-allowed opacity-40" : "cursor-pointer"
            }`}
            style={
              active
                ? {
                    background: "var(--bg-surface)",
                    color: "var(--text-primary)",
                    boxShadow: "0 1px 3px rgba(0, 0, 0, 0.08), 0 0 0 0.5px var(--border-subtle)",
                  }
                : {
                    color: "var(--text-secondary)",
                  }
            }
          >
            {opt.icon}
            <span className="truncate">{opt.label}</span>
            {opt.badge !== undefined && opt.badge !== 0 && (
              <span
                className="tabular-nums rounded-full px-1.5 py-0.2 text-[11px] font-medium"
                style={{
                  background: active ? "var(--accent-soft)" : "var(--bg-hover)",
                  color: active ? "var(--accent)" : "var(--text-secondary)",
                }}
              >
                {opt.badge}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
