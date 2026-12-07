import { useEffect, useState } from "react";
import { api } from "./api";

/** ¿Está guardada esa clave en el llavero? null mientras se mira (false si no se puede leer). */
export function useSecret(name: string): boolean | null {
  const [has, setHas] = useState<boolean | null>(null);
  useEffect(() => {
    let live = true;
    api.secretsStatus().then((s) => { if (live) setHas(!!s[name]?.set); }).catch(() => { if (live) setHas(false); });
    return () => { live = false; };
  }, [name]);
  return has;
}
