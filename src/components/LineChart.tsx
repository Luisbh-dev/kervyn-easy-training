// Gráfica de líneas en SVG para seguir el entrenamiento: líneas de 2 px, rejilla de un trazo, cursor vertical que salta
// al paso más cercano y una lectura con todas las series en ese paso. Con una sola serie no hay leyenda (el título dice
// qué es); con dos o más, leyenda con muestras de línea. Los textos van en los colores de texto, nunca en el de la serie.

import { useEffect, useMemo, useRef, useState } from "react";

export interface Series {
  name: string;
  color: string; // var(--kv-chart-1)…
  points: { x: number; y: number }[];
  /** marca cada punto (series escasas, como la evaluación) */
  dots?: boolean;
}

interface Props {
  series: Series[];
  height?: number;
  xLabel?: string;
  format?: (v: number) => string;
  xMax?: number;
  log?: boolean;
  ariaLabel: string;
}

const PAD = { top: 10, right: 16, bottom: 26, left: 52 };

function niceTicks(min: number, max: number, count = 4): number[] {
  if (!Number.isFinite(min) || !Number.isFinite(max)) return [];
  if (min === max) return [min];
  const span = max - min;
  const raw = span / count;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * magnitude).find((s) => span / s <= count) ?? magnitude * 10;
  const start = Math.ceil(min / step) * step;
  const ticks: number[] = [];
  for (let v = start; v <= max + step * 1e-9; v += step) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

export function LineChart({ series, height = 200, xLabel, format = (v) => v.toPrecision(3), xMax, ariaLabel }: Props) {
  const wrap = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(560);
  const [hover, setHover] = useState<number | null>(null);

  useEffect(() => {
    const node = wrap.current;
    if (!node) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(240, entry.contentRect.width)));
    observer.observe(node);
    return () => observer.disconnect();
  }, []);

  const all = useMemo(() => series.flatMap((s) => s.points), [series]);
  const { x0, x1, y0, y1, xs } = useMemo(() => {
    const xVals = all.map((p) => p.x);
    const yVals = all.map((p) => p.y).filter(Number.isFinite);
    const lo = yVals.length ? Math.min(...yVals) : 0;
    const hi = yVals.length ? Math.max(...yVals) : 1;
    const margin = (hi - lo) * 0.08 || Math.abs(hi) * 0.1 || 1;
    return {
      x0: xVals.length ? Math.min(...xVals) : 0,
      x1: Math.max(xMax ?? 0, xVals.length ? Math.max(...xVals) : 1),
      y0: Math.max(lo - margin, lo >= 0 ? 0 : -Infinity),
      y1: hi + margin,
      xs: Array.from(new Set(xVals)).sort((a, b) => a - b),
    };
  }, [all, xMax]);

  const innerW = width - PAD.left - PAD.right;
  const innerH = height - PAD.top - PAD.bottom;
  const sx = (x: number) => PAD.left + ((x - x0) / (x1 - x0 || 1)) * innerW;
  const sy = (y: number) => PAD.top + innerH - ((y - y0) / (y1 - y0 || 1)) * innerH;
  const yTicks = niceTicks(y0, y1);
  const xTicks = niceTicks(x0, x1, Math.max(2, Math.floor(innerW / 110)));

  const nearest = (clientX: number) => {
    const rect = wrap.current?.getBoundingClientRect();
    if (!rect || !xs.length) return null;
    const x = x0 + ((clientX - rect.left - PAD.left) / innerW) * (x1 - x0);
    let best = xs[0];
    for (const candidate of xs) if (Math.abs(candidate - x) < Math.abs(best - x)) best = candidate;
    return best;
  };

  const readout = hover == null ? [] : series.map((s) => {
    let best: { x: number; y: number } | null = null;
    for (const p of s.points) if (!best || Math.abs(p.x - hover) < Math.abs(best.x - hover)) best = p;
    return { s, p: best && Math.abs(best.x - hover) <= (x1 - x0) * 0.02 + 1e-9 ? best : null };
  });

  return (
    <div className="chart" ref={wrap}>
      {series.length > 1 && (
        <div className="legend" aria-hidden="true">
          {series.map((s) => (
            <span key={s.name}><span className="key" style={{ background: s.color }} />{s.name}</span>
          ))}
        </div>
      )}
      <svg height={height} role="img" aria-label={ariaLabel} tabIndex={0}
        onPointerMove={(e) => setHover(nearest(e.clientX))} onPointerLeave={() => setHover(null)}
        onKeyDown={(e) => {
          if (!xs.length) return;
          const index = hover == null ? xs.length - 1 : xs.indexOf(hover);
          if (e.key === "ArrowLeft") setHover(xs[Math.max(0, index - 1)]);
          if (e.key === "ArrowRight") setHover(xs[Math.min(xs.length - 1, index + 1)]);
        }}
        onBlur={() => setHover(null)}>
        <g className="grid">
          {yTicks.map((t) => <line key={t} x1={PAD.left} x2={width - PAD.right} y1={sy(t)} y2={sy(t)} />)}
        </g>
        <g className="axis">
          {yTicks.map((t) => <text key={t} x={PAD.left - 8} y={sy(t) + 3.5} textAnchor="end">{format(t)}</text>)}
          {xTicks.map((t) => <text key={t} x={sx(t)} y={height - 8} textAnchor="middle">{Math.round(t).toLocaleString()}</text>)}
          {xLabel && <text x={width - PAD.right} y={height - 8} textAnchor="end" opacity={0}>{xLabel}</text>}
        </g>
        {series.map((s) => (
          <g key={s.name}>
            {s.points.length > 1 && (
              <path className="series" stroke={s.color} d={s.points.map((p, i) => `${i ? "L" : "M"}${sx(p.x).toFixed(1)},${sy(p.y).toFixed(1)}`).join("")} />
            )}
            {(s.dots || s.points.length === 1) && s.points.map((p) => (
              <circle key={p.x} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--kv-ticket)" strokeWidth={2} />
            ))}
            {!s.dots && s.points.length > 1 && (() => {
              const last = s.points[s.points.length - 1];
              return <circle cx={sx(last.x)} cy={sy(last.y)} r={4} fill={s.color} stroke="var(--kv-ticket)" strokeWidth={2} />;
            })()}
          </g>
        ))}
        {hover != null && <line className="cross" x1={sx(hover)} x2={sx(hover)} y1={PAD.top} y2={PAD.top + innerH} />}
        {hover != null && readout.map(({ s, p }) => p && (
          <circle key={s.name} cx={sx(p.x)} cy={sy(p.y)} r={4} fill={s.color} stroke="var(--kv-ticket)" strokeWidth={2} />
        ))}
      </svg>
      {hover != null && (
        <div className="tip" style={{ left: Math.min(sx(hover) + 12, width - 170), top: 8 }}>
          <div className="small muted">{xLabel ?? "x"} {Math.round(hover).toLocaleString()}</div>
          {readout.map(({ s, p }) => (
            <div className="row" key={s.name}>
              <span className="key" style={{ background: s.color }} />
              <strong>{p ? format(p.y) : "—"}</strong>
              {series.length > 1 && <span className="muted small">{s.name}</span>}
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
