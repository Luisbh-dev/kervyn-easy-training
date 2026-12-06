// Piezas de la interfaz con la marca de Kervyn.

import { useId, type ReactNode } from "react";
import { AlertTriangle, CheckCircle2, Info, Loader2, XCircle, type LucideIcon } from "lucide-react";

/** El chip de kervyn.ai: patillas y la K calada, con el degradado del verde de kervyn-dev al azul de kervyn-data. */
export function Logo({ size = 30, light = false }: { size?: number; light?: boolean }) {
  const id = useId().replace(/:/g, "");
  const [a, b] = light ? ["var(--accent)", "var(--data)"] : ["var(--hero-accent)", "var(--hero-data)"];
  const pins = [8.75, 18.47, 28.19];
  return (
    <svg className="logo-mark" viewBox="0 0 50 40" width={size * 1.25} height={size} aria-hidden="true" focusable="false">
      <defs>
        <linearGradient id={`lm-${id}`} x1="0" y1="2" x2="0" y2="38" gradientUnits="userSpaceOnUse">
          <stop offset="0" stopColor={a} />
          <stop offset="1" stopColor={b} />
        </linearGradient>
      </defs>
      <g fill={`url(#lm-${id})`}>
        {pins.map((y) => (
          <g key={y}>
            <rect x="1.24" y={y} width="6.26" height="3.06" rx="0.92" />
            <rect x="42.5" y={y} width="6.26" height="3.06" rx="0.92" />
          </g>
        ))}
        <path fillRule="evenodd" d="M10.6 2H39.4A3.6 3.6 0 0 1 43 5.6V34.4A3.6 3.6 0 0 1 39.4 38H10.6A3.6 3.6 0 0 1 7 34.4V5.6A3.6 3.6 0 0 1 10.6 2ZM15.12 9.2H19.7V30.8H15.12ZM29.85 9.2H35.74L27.07 20L35.74 30.8H29.85L21.18 20ZM10.24 6.32A1.08 1.08 0 1 0 12.4 6.32A1.08 1.08 0 1 0 10.24 6.32Z" />
      </g>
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

export function NumberInput({ value, onChange, step, min, max, mono = true, placeholder }: {
  value: number | null; onChange: (v: number | null) => void; step?: number; min?: number; max?: number; mono?: boolean; placeholder?: string;
}) {
  return (
    <input className={`input ${mono ? "mono" : ""}`} type="number" value={value ?? ""} step={step} min={min} max={max} placeholder={placeholder}
      onChange={(e) => onChange(e.target.value === "" ? null : Number(e.target.value))} />
  );
}

export function Toggle({ checked, onChange, children, disabled }: { checked: boolean; onChange: (v: boolean) => void; children: ReactNode; disabled?: boolean }) {
  return (
    <label className={`toggle ${disabled ? "disabled" : ""}`}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span>{children}</span>
    </label>
  );
}

/** Botones de elección única. `icon` (opcional) va delante del texto de cada opción. */
export function Segmented<T extends string>({ value, options, onChange }: {
  value: T; options: { value: T; label: ReactNode; icon?: LucideIcon }[]; onChange: (v: T) => void;
}) {
  return (
    <div className="segmented" role="radiogroup">
      {options.map(({ value: option, label, icon: Icon }) => (
        <button key={option} type="button" role="radio" aria-checked={value === option} className={value === option ? "on" : ""}
          onClick={() => onChange(option)}>
          {Icon && <Icon size={14} aria-hidden="true" />}
          {label}
        </button>
      ))}
    </div>
  );
}

export function Badge({ tone = "", children, title }: { tone?: "" | "ink" | "ok" | "warn" | "danger" | "blue" | "cost" | "embed"; children: ReactNode; title?: string }) {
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
