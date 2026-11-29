// Piezas de la interfaz con la marca de Kervyn.

import type { ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Info, Loader2, XCircle } from "lucide-react";

export function Logo({ size = 30 }: { size?: number }) {
  return (
    <svg viewBox="0 0 32 32" width={size} height={size} aria-hidden="true">
      <rect width="32" height="32" rx="7" fill="var(--kv-ink)" />
      <path d="M11 7.5V24.5V17L21.5 7.5L15.4 13L22 24.5" fill="none" stroke="var(--kv-paper)" strokeWidth={size < 20 ? 2.8 : 2.6}
        strokeLinecap="round" strokeLinejoin="round" />
    </svg>
  );
}

export function Panel({ title, hint, actions, children, className = "" }: { title?: ReactNode; hint?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <section className={`panel ${className}`}>
      {(title || actions) && (
        <div className="panel-head">
          <div className="stack tight">
            {title && <h3>{title}</h3>}
            {hint && <span className="hint">{hint}</span>}
          </div>
          {actions && <div className="row">{actions}</div>}
        </div>
      )}
      {children}
    </section>
  );
}

export function Field({ label, help, children }: { label: ReactNode; help?: ReactNode; children: ReactNode }) {
  return (
    <div className="field">
      <label>{label}</label>
      {children}
      {help && <span className="help">{help}</span>}
    </div>
  );
}

export function NumberInput({ value, onChange, step, min, max, mono = true }: { value: number | null; onChange: (v: number | null) => void; step?: number; min?: number; max?: number; mono?: boolean }) {
  return (
    <input className={`input ${mono ? "mono" : ""}`} type="number" value={value ?? ""} step={step} min={min} max={max}
      onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />
  );
}

export function Toggle({ checked, onChange, children }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode }) {
  return (
    <label className="toggle">
      <input type="checkbox" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span>{children}</span>
    </label>
  );
}

export function Segmented<T extends string>({ value, options, onChange }: { value: T; options: { value: T; label: ReactNode }[]; onChange: (v: T) => void }) {
  return (
    <div className="segmented" role="radiogroup">
      {options.map((option) => (
        <button key={option.value} type="button" role="radio" aria-checked={value === option.value} className={value === option.value ? "on" : ""}
          onClick={() => onChange(option.value)}>
          {option.label}
        </button>
      ))}
    </div>
  );
}

export function Badge({ tone = "", children, title }: { tone?: "" | "ink" | "ok" | "warn" | "danger" | "blue" | "cost"; children: ReactNode; title?: string }) {
  return <span className={`badge ${tone}`} title={title}>{children}</span>;
}

export function Notice({ tone = "info", children }: { tone?: "info" | "ok" | "warn" | "danger"; children: ReactNode }) {
  const Icon = { info: Info, ok: CheckCircle2, warn: AlertTriangle, danger: XCircle }[tone];
  return (
    <div className={`notice ${tone}`} role={tone === "danger" ? "alert" : "status"}>
      <Icon size={16} />
      <div className="grow">{children}</div>
    </div>
  );
}

export function Leader({ k, v, title }: { k: ReactNode; v: ReactNode; title?: string }) {
  return (
    <div className="leader">
      <span className="k">{k}</span>
      <span className="dots" />
      <span className="v" title={title}>{v}</span>
    </div>
  );
}

export function Stat({ label, value, detail }: { label: ReactNode; value: ReactNode; detail?: ReactNode }) {
  return (
    <div className="stat">
      <span className="label">{label}</span>
      <span className="value">{value}</span>
      {detail && <span className="detail">{detail}</span>}
    </div>
  );
}

export function Meter({ value, tone = "" }: { value: number; tone?: "" | "ok" | "warn" | "danger" }) {
  const width = `${Math.max(0, Math.min(100, value * 100))}%`;
  return (
    <div className={`meter ${tone}`} role="progressbar" aria-valuenow={Math.round(value * 100)} aria-valuemin={0} aria-valuemax={100}>
      <div style={{ width }} />
    </div>
  );
}

export function Spinner({ size = 16 }: { size?: number }) {
  return <Loader2 size={size} className="spin" aria-hidden="true" />;
}

export function Empty({ icon, children, action }: { icon?: ReactNode; children: ReactNode; action?: ReactNode }) {
  return (
    <div className="empty">
      {icon}
      <div>{children}</div>
      {action}
    </div>
  );
}

/** Tabla de filas de datos (valores largos recortados; objetos como JSON). */
export function DataTable({ rows, columns, max = 8 }: { rows: Record<string, unknown>[]; columns?: string[]; max?: number }) {
  const cols = columns ?? Array.from(new Set(rows.flatMap((r) => Object.keys(r))));
  if (!rows.length) return null;
  return (
    <div className="table-wrap">
      <table className="data">
        <thead>
          <tr>{cols.map((c) => <th key={c}>{c}</th>)}</tr>
        </thead>
        <tbody>
          {rows.slice(0, max).map((row, i) => (
            <tr key={i}>
              {cols.map((c) => (
                <td key={c}><div className="clip">{cell(row[c])}</div></td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function cell(value: unknown): string {
  if (value == null) return "";
  if (typeof value === "string") return value;
  if (Array.isArray(value) && value.every((v) => v && typeof v === "object" && "role" in (v as object))) {
    return (value as { role: string; content: string }[]).map((m) => `${m.role}: ${m.content}`).join("\n");
  }
  return JSON.stringify(value);
}
