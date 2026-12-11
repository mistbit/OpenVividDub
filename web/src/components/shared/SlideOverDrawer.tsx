import type React from "react";
import { useEffect } from "react";
import { createPortal } from "react-dom";
import { X } from "lucide-react";

interface SlideOverDrawerProps {
  open: boolean;
  onClose: () => void;
  title?: string;
  subtitle?: string;
  headerSlot?: React.ReactNode;
  subHeaderSlot?: React.ReactNode;
  footerSlot?: React.ReactNode;
  maxWidthClass?: string;
  children: React.ReactNode;
}

export function SlideOverDrawer({
  open,
  onClose,
  title,
  subtitle,
  headerSlot,
  subHeaderSlot,
  footerSlot,
  maxWidthClass = "max-w-xl",
  children,
}: SlideOverDrawerProps) {
  useEffect(() => {
    if (!open) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        onClose();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return createPortal(
    <div
      className="fixed inset-0 z-50 bg-black/25 backdrop-blur-sm flex justify-end select-text"
      onClick={onClose}
    >
      <div
        className={`w-full ${maxWidthClass} apple-drawer h-full rounded-l-[24px] flex flex-col apple-fade overflow-hidden`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="px-6 py-4 apple-drawer-header flex items-center justify-between gap-3 shrink-0">
          {headerSlot ? (
            <div className="min-w-0 flex-1">{headerSlot}</div>
          ) : (
            <div className="min-w-0 flex-1">
              {title && (
                <h3 className="text-base font-bold text-[#1D1D1F] dark:text-white truncate">
                  {title}
                </h3>
              )}
              {subtitle && (
                <p className="text-xs text-[#6E6E73] dark:text-[#AEAEB2] mt-0.5 truncate">
                  {subtitle}
                </p>
              )}
            </div>
          )}

          <button
            type="button"
            onClick={onClose}
            aria-label="关闭抽屉"
            className="w-8 h-8 rounded-full bg-black/[0.05] dark:bg-white/[0.08] hover:bg-black/[0.1] dark:hover:bg-white/[0.15] text-[#6E6E73] dark:text-[#AEAEB2] flex items-center justify-center transition cursor-pointer shrink-0"
          >
            <X className="w-4 h-4" />
          </button>
        </div>

        {subHeaderSlot && (
          <div className="px-6 py-2.5 border-b border-black/[0.05] dark:border-white/[0.07] shrink-0">
            {subHeaderSlot}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-6 space-y-5">{children}</div>

        {footerSlot && (
          <div className="px-6 py-4 border-t border-black/[0.06] dark:border-white/[0.08] bg-[#FBFBFD] dark:bg-[#242426] shrink-0">
            {footerSlot}
          </div>
        )}
      </div>
    </div>,
    document.body,
  );
}
