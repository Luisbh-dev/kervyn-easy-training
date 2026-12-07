// La orden ssh que dan los proveedores para copiar («ssh -p 2222 root@1.2.3.4 -i ~/.ssh/clave»), repartida en sus campos.
export interface SshParts { host?: string; user?: string; port?: number; key?: string }

/** Opciones de ssh que llevan un valor detrás (se saltan junto con él). */
const WITH_VALUE = new Set(["-b", "-c", "-D", "-E", "-e", "-F", "-J", "-L", "-m", "-O", "-o", "-Q", "-R", "-S", "-W", "-w"]);

/** Reparte una orden ssh o un «usuario@servidor[:puerto]» pegados en el campo del servidor. null si es solo un nombre o una IP
 *  (nada que repartir) o si no se entiende. */
export function parseSsh(text: string): SshParts | null {
  const tokens = text.trim().split(/\s+/).filter(Boolean);
  if (!tokens.length || (tokens.length === 1 && !/[@:]/.test(tokens[0]))) return null;
  const out: SshParts = {};
  let dest: string | null = null;
  for (let i = tokens[0] === "ssh" ? 1 : 0; i < tokens.length; i++) {
    const tok = tokens[i];
    if (tok === "-p" || tok === "-i" || tok === "-l") {
      const value = tokens[++i];
      if (value == null) break;
      if (tok === "-p") out.port = Number(value); else if (tok === "-i") out.key = value; else out.user = value;
    } else if (/^-p\d+$/.test(tok)) out.port = Number(tok.slice(2));
    else if (WITH_VALUE.has(tok)) i++;
    else if (!tok.startsWith("-")) dest = tok;
  }
  if (!dest) return null;
  const m = dest.match(/^(?:([^@\s]+)@)?([^@\s:]+)(?::(\d+))?$/);
  if (!m) return null;
  if (m[1]) out.user = m[1];
  out.host = m[2];
  if (m[3]) out.port = Number(m[3]);
  if (out.port != null && !(Number.isInteger(out.port) && out.port > 0 && out.port < 65536)) delete out.port;
  return out;
}
