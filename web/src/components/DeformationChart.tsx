import React from "react";
import type { ClimateStation, Lang, PointSeriesItem } from "../types";
import { deformationChartAriaLabel } from "./deformationChartA11y";

interface Props {
  descSeries: PointSeriesItem[];
  ascSeries: PointSeriesItem[];
  climateStation?: ClimateStation | null;
  lang: Lang;
  emptyText: string;
}

export const DeformationChart: React.FC<Props> = ({
  descSeries,
  ascSeries,
  climateStation,
  lang,
  emptyText,
}) => {
  const allPts = [...descSeries, ...ascSeries];
  if (allPts.length === 0) {
    return (
      <div className="chart-empty">
        <span>{emptyText}</span>
      </div>
    );
  }

  const width = 540;
  const height = 225;
  const padL = 48;
  const padR = 16;
  const padT = 18;
  const padB = 34;
  const plotW = width - padL - padR;
  const plotH = height - padT - padB;

  const times = allPts.map((p) => new Date(p.date).getTime());
  const minT = Math.min(...times);
  const maxT = Math.max(...times);
  const tSpan = Math.max(maxT - minT, 86400_000);

  const vals = allPts.map((p) => p.displacement_mm);
  const rawMin = Math.min(0, ...vals);
  const rawMax = Math.max(5, ...vals);
  const vPad = Math.max(5, (rawMax - rawMin) * 0.12);
  const yMin = rawMin - vPad;
  const yMax = rawMax + vPad;

  const xOf = (dateStr: string) => padL + ((new Date(dateStr).getTime() - minT) / tSpan) * plotW;
  const yOf = (val: number) => padT + ((yMax - val) / Math.max(yMax - yMin, 1)) * plotH;

  const makePath = (pts: PointSeriesItem[]) =>
    pts
      .map((p, i) => `${i === 0 ? "M" : "L"}${xOf(p.date).toFixed(1)},${yOf(p.displacement_mm).toFixed(1)}`)
      .join(" ");

  const zeroY = yOf(0);
  const yTicks = Array.from(new Set([yMax, (yMax + yMin) / 2, yMin].map((v) => Math.round(v))));

  const precipBars =
    climateStation?.monthly.filter((m) => {
      const mid = new Date(`${m.month}-15`).getTime();
      return mid >= minT - 20 * 86400_000 && mid <= maxT + 20 * 86400_000;
    }) ?? [];
  const maxPrecip = Math.max(10, ...precipBars.map((b) => b.precipitation_mm));

  return (
    <div className="chart-wrap">
      <svg
        viewBox={`0 0 ${width} ${height}`}
        className="svg-chart"
        style={{ direction: "ltr" }}
        role="img"
        aria-label={deformationChartAriaLabel(lang)}
      >
        <rect x={padL} y={padT} width={plotW} height={plotH} rx={4} className="chart-bg" />

        {precipBars.map((b) => {
          const bx = xOf(`${b.month}-15`);
          const clampedX = Math.max(padL, Math.min(padL + plotW - 10, bx - 5));
          const bh = (b.precipitation_mm / maxPrecip) * (plotH * 0.28);
          return (
            <rect key={b.month} x={clampedX} y={padT + plotH - bh} width={10} height={bh} className="precip-bar">
              <title>{`${b.month}: ${b.precipitation_mm} mm precip`}</title>
            </rect>
          );
        })}

        {yTicks.map((tv) => (
          <g key={tv}>
            <line x1={padL} y1={yOf(tv)} x2={padL + plotW} y2={yOf(tv)} className="grid-line" />
            <text x={padL - 6} y={yOf(tv) + 4} textAnchor="end" className="axis-label">
              {tv}
            </text>
          </g>
        ))}

        <line x1={padL} y1={zeroY} x2={padL + plotW} y2={zeroY} className="zero-line" />

        {descSeries.length > 0 && (
          <>
            <path d={makePath(descSeries)} className="series-line desc-line" />
            {descSeries.map((p) => (
              <circle key={`d-${p.date}`} cx={xOf(p.date)} cy={yOf(p.displacement_mm)} r={3.5} className="series-dot desc-dot">
                <title>{`DESC ${p.date}: ${p.displacement_mm} mm`}</title>
              </circle>
            ))}
          </>
        )}

        {ascSeries.length > 0 && (
          <>
            <path d={makePath(ascSeries)} className="series-line asc-line" />
            {ascSeries.map((p) => (
              <circle key={`a-${p.date}`} cx={xOf(p.date)} cy={yOf(p.displacement_mm)} r={3.5} className="series-dot asc-dot">
                <title>{`ASC ${p.date}: ${p.displacement_mm} mm`}</title>
              </circle>
            ))}
          </>
        )}

        <text x={padL} y={height - 10} textAnchor="start" className="axis-label">
          {new Date(minT).toISOString().slice(0, 10)}
        </text>
        <text x={padL + plotW} y={height - 10} textAnchor="end" className="axis-label">
          {new Date(maxT).toISOString().slice(0, 10)}
        </text>
        <text x={14} y={padT + 10} className="axis-unit">
          mm
        </text>
      </svg>

      <div className="chart-legend">
        <span className="legend-chip">
          <i className="dot desc" /> {lang === "fa" ? "گذر نزولی (Desc)" : "Descending LOS"}
        </span>
        <span className="legend-chip">
          <i className="dot asc" /> {lang === "fa" ? "گذر صعودی (Asc)" : "Ascending LOS"}
        </span>
        <span className="legend-chip">
          <i className="dot precip" /> {lang === "fa" ? "میله بارش ماهانه (ERA5)" : "Monthly Precip (ERA5)"}
        </span>
      </div>
    </div>
  );
};
