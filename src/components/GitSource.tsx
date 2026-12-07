// Repositorio de GitHub o GitLab como origen de datos: elegir, bajar una rama y decidir qué se usa.

import { useEffect, useMemo, useRef, useState } from "react";
import { api, REPO_EXTENSIONS, type GitProvider } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import type { GitFetched, GitOrigin, GitRepo, Task } from "../lib/types";
import { joinPath } from "../lib/parts";
import * as f from "../lib/format";
import { Badge, Field, Notice, Segmented, Spinner } from "./ui";

export interface GitChoice { path: string; kind: "repo" | "file" | "images"; extensions: string[]; origin: GitOrigin }

type Kind = GitChoice["kind"];

/** Texto de un error venga como cadena o como Error. */
function errText(e: unknown): string {
  return typeof e === "string" ? e : e instanceof Error ? e.message : String(e);
}

/** Selector de repositorios: cada vez que se pulsa el botón final se entrega una parte (`onPick`); `addLabel` es el texto de ese botón. */
export function GitSource({ task, addLabel, onPick }: { task: Task; addLabel: string; onPick: (choice: GitChoice) => void }) {
  const t = useT();
  const gitlabHost = useStore((s) => s.gitlabHost);
  const go = useStore((s) => s.go);

  const [provider, setProvider] = useState<GitProvider>("github");
  const host = provider === "gitlab" ? (gitlabHost || null) : null;

  const [repos, setRepos] = useState<GitRepo[] | null>(null);
  const [reposError, setReposError] = useState<string | null>(null);
  const [filter, setFilter] = useState("");
  const [address, setAddress] = useState("");

  // `repo` es la dirección con la que se abrió (la de la lista o la que se escribió): con ella se baja, para no perder el servidor.
  const [repo, setRepo] = useState<string | null>(null);
  const [repoHost, setRepoHost] = useState<string | null>(null);
  const [branches, setBranches] = useState<string[]>([]);
  const [branch, setBranch] = useState("");
  const [opening, setOpening] = useState(false);
  const [openError, setOpenError] = useState<string | null>(null);

  const [fetching, setFetching] = useState(false);
  const [fetchError, setFetchError] = useState<string | null>(null);
  const [fetched, setFetched] = useState<GitFetched | null>(null);

  const [kind, setKind] = useState<Kind | null>(null);
  const [file, setFile] = useState("");
  const [folder, setFolder] = useState("");
  const [extText, setExtText] = useState("");

  // Para ignorar respuestas de una lista que ya no es la actual (cambio rápido de servicio).
  const listSeq = useRef(0);
  // Lo mismo para abrir un repositorio y para bajar una rama.
  const openSeq = useRef(0);
  const fetchSeq = useRef(0);

  // Tus repositorios: al montar y al cambiar de servicio.
  useEffect(() => {
    const seq = ++listSeq.current;
    setRepos(null);
    setReposError(null);
    api.gitRepos(provider, host, "")
      .then((list) => { if (seq === listSeq.current) setRepos(list); })
      .catch((e) => { if (seq === listSeq.current) { setRepos([]); setReposError(errText(e)); } });
  }, [provider, host]);

  const noToken = reposError != null && /^(Guarda tu token|Hace falta un token)/.test(reposError);

  const shown = useMemo(() => {
    const q = filter.trim().toLowerCase();
    if (!repos) return [];
    return q ? repos.filter((r) => r.id.toLowerCase().includes(q) || (r.description ?? "").toLowerCase().includes(q)) : repos;
  }, [repos, filter]);

  // Qué se puede usar del repositorio según la tarea (en OCR, una carpeta de imágenes o un fichero que las nombra).
  const kinds: Kind[] = [];
  if (task === "cpt" || task === "sft") kinds.push("repo");
  if (task === "ocr") kinds.push("images");
  kinds.push("file");

  const changeProvider = (p: GitProvider) => {
    if (p === provider) return;
    openSeq.current++;
    fetchSeq.current++;
    setOpening(false);
    setFetching(false);
    setProvider(p);
    setRepo(null);
    setRepoHost(null);
    setBranches([]);
    setBranch("");
    setFetched(null);
    setFetchError(null);
    setOpenError(null);
  };

  // Abre un repositorio (de la lista o por su dirección) y trae sus ramas.
  const open = async (target: string) => {
    const seq = ++openSeq.current;
    fetchSeq.current++;
    setFetching(false);
    setOpening(true);
    setOpenError(null);
    setFetched(null);
    setFetchError(null);
    try {
      const r = await api.gitBranches(provider, host, target);
      if (seq !== openSeq.current) return;
      setRepo(target);
      // el servidor solo se recuerda si no es el de siempre (github.com o el GitLab de los Ajustes)
      const norm = (h: string | null | undefined) => (h ?? "").replace(/^https?:\/\//, "").replace(/\/+$/, "").toLowerCase();
      const usual = provider === "gitlab" ? norm(gitlabHost || "gitlab.com") : "github.com";
      setRepoHost(r.host && norm(r.host) !== usual ? r.host : null);
      setBranches(r.branches);
      setBranch(r.branch ?? r.repo.default_branch ?? r.branches[0] ?? "");
    } catch (e) {
      if (seq === openSeq.current) setOpenError(errText(e));
    } finally {
      if (seq === openSeq.current) setOpening(false);
    }
  };

  const fetchBranch = async (repoId: string, br: string, prov: GitProvider = provider) => {
    const seq = ++fetchSeq.current;
    setFetching(true);
    setFetchError(null);
    setFetched(null);
    try {
      const r = await api.gitFetch(prov, prov === "gitlab" ? (gitlabHost || null) : null, repoId, br || null);
      if (seq !== fetchSeq.current) return;
      setFetched(r);
      // Valores por defecto de lo que se puede usar.
      const present = new Set(r.extensions.map(([e]) => e));
      const exts = REPO_EXTENSIONS.filter((e) => present.has(e));
      setExtText((exts.length ? exts : REPO_EXTENSIONS).join(", "));
      setFile(r.data_files[0] ?? "");
      setFolder(r.image_folders[0]?.[0] ?? "");
      setKind((k) => (k && kinds.includes(k) ? k : kinds[0]));
    } catch (e) {
      if (seq === fetchSeq.current) setFetchError(errText(e));
    } finally {
      if (seq === fetchSeq.current) setFetching(false);
    }
  };

  const parsedExts = () => extText.split(/[,\s]+/).map((e) => e.trim().replace(/^\./, "").toLowerCase()).filter(Boolean);

  // Lo elegido (si la tarea cambió y ya no vale, la primera opción de la tarea).
  const current: Kind = kind && kinds.includes(kind) ? kind : kinds[0];
  const choice = (): GitChoice | null => {
    if (!fetched) return null;
    const base = { provider: fetched.provider as GitProvider, host: repoHost, repo: fetched.repo, branch: fetched.branch, commit: fetched.commit };
    if (current === "repo") {
      const extensions = parsedExts();
      return extensions.length ? { path: fetched.path, kind: current, extensions, origin: { ...base, path: "." } } : null;
    }
    const rel = current === "file" ? file : folder;
    if (!rel) return null;
    return { path: joinPath(fetched.path, rel), kind: current, extensions: [], origin: { ...base, path: rel } };
  };
  const ready = choice();
  // las extensiones de la lista se activan y se quitan con un clic; el campo de texto vale para las que no salen en ella
  const exts = parsedExts();
  const toggleExt = (e: string) => setExtText((exts.includes(e) ? exts.filter((x) => x !== e) : [...exts, e]).join(", "));

  const kindLabel: Record<Kind, string> = { repo: t("git.useAll"), file: t("git.useFile"), images: t("git.useImages") };

  return (
    <div className="stack">
      <Field label={t("git.provider")}>
        <Segmented<GitProvider> value={provider} onChange={changeProvider}
          options={[{ value: "github", label: "GitHub" }, { value: "gitlab", label: "GitLab" }]} />
      </Field>

      <Field label={t("git.mine")}>
        {noToken ? (
          <Notice tone="warn">
            <div className="row wrap" style={{ alignItems: "center" }}>
              <span>{t("git.noToken", { p: provider === "gitlab" ? "GitLab" : "GitHub" })}</span>
              <button className="btn small" onClick={() => go("settings")}>{t("git.toSettings")}</button>
            </div>
          </Notice>
        ) : reposError ? (
          <Notice tone="danger"><span className="small mono">{reposError}</span></Notice>
        ) : repos === null ? (
          <div className="row small muted" style={{ alignItems: "center" }}><Spinner /></div>
        ) : (
          <div className="stack tight">
            <input className="input" value={filter} placeholder={t("git.filter")} onChange={(e) => setFilter(e.target.value)}
              onKeyDown={(e) => { if (e.key === "Enter" && shown.length === 1) open(shown[0].id); }} />
            <div className="panel flush" style={{ maxHeight: 220, overflow: "auto" }}>
              <div className="model-list">
                {shown.map((r) => (
                  <button key={r.id} className={`model-row ${repo === r.id ? "on" : ""}`} aria-pressed={repo === r.id} title={r.id} onClick={() => open(r.id)}>
                    <span className="stack tight" style={{ gap: 2 }}>
                      <span className="id">{r.id}</span>
                      {r.description && <span className="small muted" style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{r.description}</span>}
                    </span>
                    {r.private && <span className="meta"><Badge tone="warn">{t("git.private")}</Badge></span>}
                  </button>
                ))}
              </div>
              {shown.length === 0 && (
                <div className="small muted" style={{ padding: "10px 14px" }}>
                  {filter.trim() ? t("git.noMatch", { q: filter.trim() }) : t("git.noRepos", { p: provider === "gitlab" ? "GitLab" : "GitHub" })}
                </div>
              )}
            </div>
          </div>
        )}
      </Field>

      <Field label={t("git.address")}>
        <div className="row">
          <input className="input mono grow" value={address} placeholder={t("git.addressPlaceholder")} onChange={(e) => setAddress(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && address.trim()) open(address.trim()); }} />
          <button className="btn" disabled={!address.trim() || opening} onClick={() => open(address.trim())}>{t("git.open")}</button>
        </div>
      </Field>

      {opening && <div className="row small muted" style={{ alignItems: "center" }}><Spinner /></div>}
      {openError && <Notice tone="danger"><span className="small mono">{openError}</span></Notice>}

      {repo && !opening && (
        <div className="grid two">
          <Field label={t("git.branch")}>
            {branches.length > 0 ? (
              <select className="select mono" value={branch} onChange={(e) => { fetchSeq.current++; setFetching(false); setBranch(e.target.value); setFetched(null); }}>
                {branches.map((b) => <option key={b} value={b}>{b}</option>)}
              </select>
            ) : (
              <input className="input mono" value={branch} onChange={(e) => { fetchSeq.current++; setFetching(false); setBranch(e.target.value); setFetched(null); }} />
            )}
          </Field>
          <div className="row" style={{ alignItems: "flex-end" }}>
            <button className="btn primary" disabled={fetching} onClick={() => fetchBranch(repo, branch)}>
              {fetched ? t("git.refetch") : t("git.fetch")}
            </button>
          </div>
        </div>
      )}

      {fetching && <div className="row small muted" style={{ alignItems: "center" }}><Spinner /> {t("git.fetching")}</div>}
      {fetchError && <Notice tone="danger"><span className="small mono">{fetchError}</span></Notice>}

      {fetched && !fetching && (
        <div className="stack">
          <div className="row wrap" style={{ alignItems: "center" }}>
            <span className="small">{t("git.fetched", { files: f.num(fetched.files, 0), size: f.num(fetched.size_mb, 1) })}</span>
            {fetched.commit && <span className="small mono muted">{fetched.commit.slice(0, 7)}</span>}
          </div>

          {fetched.lfs_pointers > 0 && (
            <Notice tone="warn"><span className="small">{t("git.lfs", { n: f.num(fetched.lfs_pointers, 0) })}</span></Notice>
          )}

          <Field label={t("git.use")}>
            <Segmented<Kind> value={current} onChange={setKind} options={kinds.map((k) => ({ value: k, label: kindLabel[k] }))} />
          </Field>

          {current === "repo" && (
            <div className="stack tight">
              <span className="small muted">{t("git.useAllHelp")}</span>
              {fetched.extensions.length > 0 && (
                <div className="row wrap">
                  {fetched.extensions.map(([e, n]) => (
                    <button type="button" key={e} className={`badge pick ${exts.includes(e) ? "ok" : ""}`} aria-pressed={exts.includes(e)} onClick={() => toggleExt(e)}>
                      {e} · {f.num(n, 0)}
                    </button>
                  ))}
                </div>
              )}
              <Field label={t("git.extensions")} help={t("git.extensionsHelp")}>
                <input className="input mono" value={extText} onChange={(e) => setExtText(e.target.value)} />
              </Field>
            </div>
          )}

          {current === "file" && (
            fetched.data_files.length > 0 ? (
              <select className="select mono" value={file} onChange={(e) => setFile(e.target.value)}>
                {fetched.data_files.map((p) => <option key={p} value={p}>{p}</option>)}
              </select>
            ) : <span className="small muted">{t("git.noData")}</span>
          )}

          {current === "images" && (
            fetched.image_folders.length > 0 ? (
              <select className="select mono" value={folder} onChange={(e) => setFolder(e.target.value)}>
                {fetched.image_folders.map(([p, n]) => <option key={p} value={p}>{p} · {t("git.examples", { n: f.num(n, 0) })}</option>)}
              </select>
            ) : <span className="small muted">{t("git.noImages")}</span>
          )}

          <div className="row">
            <button className="btn primary" disabled={!ready} onClick={() => ready && onPick(ready)}>{addLabel}</button>
          </div>
        </div>
      )}
    </div>
  );
}
