// Identificadores del Hub a partir de lo que se pegue: «org/nombre» o su dirección de huggingface.co / hf.co.
function hubId(raw: string, dataset: boolean): string | null {
  let s = raw.trim().replace(/^(https?:\/\/)?(www\.)?(huggingface|hf)\.co\//i, "");
  if (dataset) s = s.replace(/^datasets\//, "");
  s = s.split(/[?#]/)[0];
  const id = s.split("/").filter(Boolean).slice(0, 2).join("/");
  return /^[\w.-]+\/[\w.-]+$/.test(id) ? id : null;
}

/** «org/modelo» de lo pegado (identificador o enlace, con /tree/main, ?… o #…), o null si no tiene esa forma. */
export const hubModelId = (raw: string): string | null => hubId(raw, false);

/** «org/conjunto» de lo pegado (identificador o enlace con /datasets/…), o null si no tiene esa forma. */
export const hubDatasetId = (raw: string): string | null => hubId(raw, true);
