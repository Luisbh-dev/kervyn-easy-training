// Abrir en el asistente un borrador ya hecho (el de una ejecución anterior o una configuración guardada en JSON).
import { api } from "./api";
import { dataParts, loadPartPreview, partKey, partRows } from "./parts";
import { useStore } from "./store";
import type { Draft } from "./types";

/** Abre `draft` en el asistente, en el paso `step`, y pide lo que se sabría si se hubiera elegido a mano: la ficha del modelo, las
 *  filas y muestras de cada parte y la revisión de los ficheros. Lo que llegue tarde y ya no sea de este borrador se tira. */
export function openDraft(draft: Draft, step: number): void {
  const store = useStore.getState();
  store.loadDraft(draft, step);
  // lo que llegue tarde y ya no sea de este borrador (se descartó o se abrió otro) se tira
  const seq = useStore.getState().draftSeq;
  const same = () => useStore.getState().draftSeq === seq;
  if (draft.model.id) api.hfModel(draft.model.id).then((m) => { if (same()) store.setModel(m); }).catch(() => undefined);
  const parts = dataParts(draft.data);
  if (parts.length) {
    // las filas son la suma de las partes, cada una con su tope (si alguna no se puede leer o no se sabe, se queda sin estimar)
    // cada parte se lee por separado: una que falte no impide guardar la muestra de las demás (de ahí sale si se pueden juntar)
    // con el tope de filas de cada parte: si se quita («Usar todas») mientras tanto, las filas de aquí ya no valen
    const signature = (list: typeof parts) => list.map((p) => `${partKey(p)}#${p.max_rows ?? ""}`).join("\n");
    Promise.allSettled(parts.map((p) => loadPartPreview(p, draft.task))).then((results) => {
      const now = useStore.getState();
      // si mientras tanto se descartó o se abrió otra configuración, o cambiaron las partes, el resultado se tira
      if (!same() || signature(dataParts(now.draft.data)) !== signature(parts)) return;
      results.forEach((r, i) => { if (r.status === "fulfilled") now.setPartSample(partKey(parts[i]), { columns: r.value.columns, rows: r.value.rows, kind: r.value.kind }); });
      const totals = results.map((r, i) => (r.status === "fulfilled" ? partRows(parts[i], r.value.total) : null));
      now.setRows(totals.every((n) => n != null) ? (totals as number[]).reduce((n, m) => n + m, 0) : null);
    });
    // la revisión es de lo que no es del Hub
    const local = parts.filter((p) => p.source !== "hub");
    const checked = (list: typeof parts) => list.filter((p) => p.source !== "hub").map((p) => `${p.train}|${p.extensions.join(",")}`).join("\n");
    // la revisión solo vale si siguen siendo los mismos ficheros (si se quitó uno mientras tanto, ya hay otra en marcha)
    if (local.length) api.dataStats(local.map((p) => ({ path: p.train, extensions: p.extensions })), draft.task, draft.data.columns)
      .then((r) => { if (same() && checked(dataParts(useStore.getState().draft.data)) === checked(parts)) store.setStats(r); }).catch(() => undefined);
  }
}
