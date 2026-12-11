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
      className={`apple-segmented-track inline-flex items-center ${fullWidth ? "w-full" : ""} ${className}`}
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
            className={`relative flex items-center justify-center gap-1.5 transition-all duration-150 select-none ${
              fullWidth ? "flex-1" : ""
            } ${size === "sm" ? "px-2.5 py-1 text-xs" : "px-3.5 py-1.5 text-xs"} ${
              opt.disabled ? "cursor-not-allowed opacity-40" : "cursor-pointer"
            } ${
              active
                ? "apple-seg-active"
                : "text-[#6E6E73] dark:text-[#AEAEB2] font-medium hover:text-[#1D1D1F] dark:hover:text-white rounded-[8px]"
            }`}
          >
            {opt.icon}
            <span className="truncate">{opt.label}</span>
            {opt.badge !== undefined && opt.badge !== 0 && (
              <span
                className={`tabular-nums rounded-full px-1.5 py-0.5 text-[10.5px] font-semibold leading-none ${
                  active
                    ? "bg-[#EAF4FF] text-[#007AFF] dark:bg-[#007AFF]/20 dark:text-[#409CFF]"
                    : "bg-black/[0.06] dark:bg-white/[0.1] text-[#6E6E73] dark:text-[#AEAEB2]"
                }`}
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
