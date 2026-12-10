import type { Lang } from "../types";

export function deformationChartAriaLabel(lang: Lang): string {
  return lang === "fa"
    ? "سری زمانی جابه‌جایی در راستای خط دید (LOS)"
    : "LOS displacement time series";
}
