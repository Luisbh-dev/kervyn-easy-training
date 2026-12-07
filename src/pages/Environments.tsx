import { useEffect, useState } from "react";
import { Cloud, KeyRound, Monitor, Pencil, PlugZap, Plus, Rocket, Server, Star, Trash2, Wrench } from "lucide-react";
import { api, pickKey } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { targetFor } from "../lib/presets";
import { parseSsh } from "../lib/ssh";
import * as f from "../lib/format";
import type { CloudGpu, SshEnv } from "../lib/types";
import { Badge, Empty, Field, Leader, Notice, NumberInput, Panel, Spinner } from "../components/ui";
import { LiveMachines } from "../components/LiveMachines";

const blank = (): SshEnv => ({ id: "", name: "", host: "", port: 22, user: "root", key: null, notes: null, probe: null, checked: null, created: null });

/** Estado de un servidor según su última prueba. */
export function serverState(env: SshEnv): "ready" | "nogpu" | "down" | "untested" {
  if (!env.probe || !env.checked) return "untested";
  if (!env.probe.ok) return "down";
  return env.probe.gpus.length ? "ready" : "nogpu";
}

export function Environments() {
  const t = useT();
  const { system, engine, envs, setEnvs, defaultEnv, setDefaultEnv, resetDraft, edit, go, setStep } = useStore();
  const setup = useStore((s) => s.setup);
  const setupEngine = useStore((s) => s.setupEngine);
  const [editing, setEditing] = useState<SshEnv | null>(null);
  const [formError, setFormError] = useState<string | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [keys, setKeys] = useState<Record<string, { set: boolean; masked?: string }>>({});

  const reload = () => api.envList().then(setEnvs).catch((e) => setError(String(e)));
  useEffect(() => {
    reload();
    api.secretsStatus().then(setKeys).catch(() => setKeys({}));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const check = async (id: string) => {
    setBusy(id);
    setError(null);
    try {
      const updated = await api.envCheck(id);
      setEnvs(useStore.getState().envs.map((e) => (e.id === id ? updated : e)));
    } catch (e) {
      setError(String(e));
    } finally {
      setBusy(null);
    }
  };

  const save = async (env: SshEnv) => {
    setFormError(null);
    try {
      const saved = await api.envSave(env);
      setEditing(null);
      await reload();
      check(saved.id);
    } catch (e) {
      setFormError(String(e));
    }
  };

  /** Abre el formulario (nuevo o de un servidor guardado) sin el error de la vez anterior. */
  const openForm = (env: SshEnv) => { setFormError(null); setEditing(env); };

  const remove = async (id: string) => {
    await api.envDelete(id).catch((e) => setError(String(e)));
    if (defaultEnv === `ssh:${id}`) setDefaultEnv("local");
    reload();
  };

  /** Empieza un ajuste nuevo en este entorno. */
  const trainHere = (env: string) => {
    // Si ya hay un ajuste empezado, se conserva: solo se cambia dónde se entrena y se va al paso «Dónde».
    if (useStore.getState().draftStarted()) {
      edit((d) => ({ ...d, target: targetFor(env, useStore.getState().envs) }));
      setStep(3);
      go("new");
      return;
    }
    resetDraft();
    edit((d) => ({ ...d, target: targetFor(env, useStore.getState().envs) }));
    go("new");
  };

  const gpu = system?.gpus[0];
  // en un Mac con Intel esta máquina no entrena: ni «Usar» ni «Predeterminado» ni preparar el motor
  const noLocal = system?.local_training === false;
  const noLocalText = system?.local_reason === "rosetta" ? t("local.rosetta") : t("local.intelMac");
  return (
    <div className="page fade-in">
      <div className="page-head">
        <div className="stack tight">
          <span className="eyebrow">{t("envs.eyebrow")}</span>
          <h1>{t("envs.title")}</h1>
        </div>
      </div>
      <p className="muted" style={{ margin: 0, maxWidth: "60em" }}>{t("envs.lead")} <span className="small">{t("envs.defaultHelp")}</span></p>
      <LiveMachines />
      {error && <Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{error}</span></Notice>}

      <Panel className={defaultEnv === "local" ? "feature" : ""} title={<span className="row"><Monitor size={17} />{t("envs.local")}</span>}
        hint={system ? `${system.host} · ${system.os} · ${system.arch}` : undefined}
        actions={<>
          {!system ? null : noLocal ? <Badge tone="warn">{t("home.engineUnavailable")}</Badge> : !gpu ? <Badge tone="warn">CPU</Badge>
            : engine?.ready ? <Badge tone="ok">{t("envs.ready")}</Badge> : <Badge tone="warn">{t("envs.engineMissing")}</Badge>}
          {!noLocal && <DefaultButton id="local" />}
          {!noLocal && <button className="btn small primary" onClick={() => trainHere("local")}><Rocket size={14} />{t("envs.use")}</button>}
        </>}>
        {!system ? <Spinner /> : (
          <div className="grid two" style={{ alignItems: "start" }}>
            <div className="stack tight">
              {system.gpus.map((g, i) => (
                <div className="row" key={i}><strong className="grow">{g.name}</strong><Badge tone="ink">{f.gb(g.memory_gb, 0)}</Badge>{g.cuda && <Badge>CUDA {g.cuda}</Badge>}</div>
              ))}
              {noLocal && <Notice tone="warn">{noLocalText}</Notice>}
              {!gpu && !noLocal && <span className="small muted">{t("home.noGpu")}</span>}
              {!engine?.ready && !noLocal && (
                <div className="row wrap">
                  <span className="small muted">{setup.running ? t("home.engineRunning") : t("envs.engineNeeded")}</span>
                  <button className="btn small" disabled={setup.running} onClick={() => setupEngine()}>
                    {setup.running ? <Spinner size={14} /> : <Wrench size={14} />}{t("home.engineSetup")}
                  </button>
                </div>
              )}
              {!engine?.ready && !noLocal && setup.error && <Notice tone="danger"><span className="small mono">{setup.error}</span></Notice>}
            </div>
            <div className="leaders small">
              <Leader k={t("common.cpu")} v={`${system.cpu} · ${system.cpus}`} />
              <Leader k={t("common.ram")} v={f.gb(system.ram_gb, 0)} />
              <Leader k={t("common.disk")} v={f.gb(system.disk_free_gb, 0)} />
            </div>
          </div>
        )}
      </Panel>

      <Panel title={<span className="row"><Server size={17} />{t("envs.ssh")}</span>} hint={t("envs.sshHelp")}
        actions={<button className="btn small" onClick={() => openForm(blank())}><Plus size={14} />{t("envs.add")}</button>}>
        <div className="stack">
          {editing && <ServerForm value={editing} error={formError} onCancel={() => setEditing(null)} onSave={save} />}
          {envs.length === 0 && !editing ? <Empty icon={<Server size={22} />}>{t("envs.none")}</Empty> : (
            <div className="env-grid">
              {envs.map((env) => <ServerCard key={env.id} env={env} busy={busy === env.id} onTest={() => check(env.id)} onEdit={() => openForm(env)}
                onDelete={() => remove(env.id)} onTrain={trainHere} />)}
            </div>
          )}
        </div>
      </Panel>

      <Panel title={<span className="row"><Cloud size={17} />{t("envs.cloud")}</span>} hint={t("envs.cloudHelp")}>
        <div className="env-grid">
          <CloudCard id="runpod" title="RunPod" hasKey={keys.runpod_api_key?.set} masked={keys.runpod_api_key?.masked} onTrain={trainHere}
            load={async () => ({ gpus: await api.runpodGpus("SECURE", "europe"), balance: await api.runpodBalance() })} />
          <CloudCard id="vast" title="Vast.ai" hasKey={keys.vast_api_key?.set} masked={keys.vast_api_key?.masked} onTrain={trainHere}
            load={async () => ({ gpus: await api.vastOffers(16, "europe", 2, 60), balance: await api.vastBalance() })} />
        </div>
      </Panel>
    </div>
  );
}

function DefaultButton({ id }: { id: string }) {
  const t = useT();
  const { defaultEnv, setDefaultEnv } = useStore();
  return defaultEnv === id
    ? <Badge tone="ok"><Star size={11} />{t("envs.default")}</Badge>
    : <button className="btn small ghost" onClick={() => setDefaultEnv(id)}><Star size={14} />{t("envs.makeDefault")}</button>;
}

function ServerCard({ env, busy, onTest, onEdit, onDelete, onTrain }: {
  env: SshEnv; busy: boolean; onTest: () => void; onEdit: () => void; onDelete: () => void; onTrain: (id: string) => void;
}) {
  const t = useT();
  const defaultEnv = useStore((s) => s.defaultEnv);
  const [confirm, setConfirm] = useState(false);
  const state = serverState(env);
  const id = `ssh:${env.id}`;
  return (
    <div className={`env-card ${defaultEnv === id ? "default" : ""}`}>
      <div className="head">
        <div className="stack tight" style={{ minWidth: 0 }}>
          <span className="name"><Server size={16} />{env.name}</span>
          <span className="addr" title={`${env.user}@${env.host}:${env.port}`}>{env.user}@{env.host}:{env.port}</span>
        </div>
        {busy ? <Spinner /> : state === "ready" ? <Badge tone="ok">{t("envs.ready")}</Badge> : state === "nogpu" ? <Badge tone="warn">{t("envs.noGpu")}</Badge>
          : state === "down" ? <Badge tone="danger">{t("envs.unreachable")}</Badge> : <Badge>{t("envs.never")}</Badge>}
      </div>
      {env.probe?.gpus.map((g, i) => (
        <div className="gpu" key={i}><strong className="grow">{g.name}</strong><Badge tone="ink">{f.gb(g.memory_gb, 0)}</Badge>{g.cuda && <Badge>CUDA {g.cuda}</Badge>}</div>
      ))}
      {state === "down" && <span className="meta">{env.probe?.message}</span>}
      {env.probe?.ok && <span className="meta">{[env.probe.os, env.probe.python, env.probe.disk].filter(Boolean).join(" · ")}</span>}
      {env.notes && <span className="small muted">{env.notes}</span>}
      <span className="meta">{env.key ? <><KeyRound size={11} /> {env.key} · </> : null}{env.checked ? t("envs.checked", { when: f.when(env.checked) }) : t("envs.never")}</span>
      <div className="actions">
        <button className="btn small primary" disabled={state === "down"} onClick={() => onTrain(id)}><Rocket size={14} />{t("envs.use")}</button>
        <button className="btn small" disabled={busy} onClick={onTest}><PlugZap size={14} />{t("envs.test")}</button>
        <button className="btn small ghost" onClick={onEdit}><Pencil size={14} />{t("envs.edit")}</button>
        <DefaultButton id={id} />
        {confirm
          ? <button className="btn small danger" onClick={onDelete} onBlur={() => setConfirm(false)} autoFocus><Trash2 size={14} />{t("envs.confirm")}</button>
          : <button className="btn small ghost" onClick={() => setConfirm(true)} title={t("envs.delete")} aria-label={t("envs.delete")}><Trash2 size={14} /></button>}
      </div>
    </div>
  );
}

function ServerForm({ value, error, onSave, onCancel }: { value: SshEnv; error: string | null; onSave: (env: SshEnv) => Promise<void>; onCancel: () => void }) {
  const t = useT();
  const [env, setEnv] = useState(value);
  const [saving, setSaving] = useState(false);
  useEffect(() => setEnv(value), [value]);
  const set = (change: Partial<SshEnv>) => setEnv((e) => ({ ...e, ...change }));
  const valid = !!env.host.trim() && !!env.user.trim();
  // Si en el campo del servidor se pegó una orden ssh («ssh -p 2222 root@host -i clave») o «usuario@host», se reparte en sus campos.
  const split = (e: SshEnv): SshEnv => {
    const p = parseSsh(e.host);
    return p ? { ...e, ...p, key: p.key ?? e.key } : e;
  };
  const submit = async () => {
    if (!valid || saving) return;
    const final = split(env);
    setEnv(final);
    setSaving(true);
    try { await onSave(final); } finally { setSaving(false); }
  };
  return (
    <form className="panel feature fade-in" onSubmit={(e) => { e.preventDefault(); submit(); }} onKeyDown={(e) => { if (e.key === "Escape") onCancel(); }}>
      <div className="stack">
        <h3>{value.id ? t("envs.editing", { name: value.name || value.host }) : t("envs.newServer")}</h3>
        <div className="grid" style={{ gridTemplateColumns: "minmax(0, 1.2fr) minmax(0, 2fr) 96px minmax(0, 1fr)" }}>
          <Field label={t("envs.name")}><input className="input" value={env.name} placeholder={t("envs.namePlaceholder")} onChange={(e) => set({ name: e.target.value })} autoFocus /></Field>
          <Field label={t("compute.host")} help={t("envs.hostHelp")}>
            <input className="input mono" value={env.host} placeholder={t("envs.hostPlaceholder")} onChange={(e) => set({ host: e.target.value })} onBlur={() => setEnv((cur) => split(cur))} />
          </Field>
          <Field label={t("compute.port")}><NumberInput value={env.port} min={1} onChange={(v) => set({ port: Math.round(v ?? 22) })} /></Field>
          <Field label={t("compute.user")}><input className="input mono" value={env.user} onChange={(e) => set({ user: e.target.value })} /></Field>
        </div>
        <div className="grid two">
          <Field label={t("compute.key")}>
            <div className="row">
              <input className="input mono" value={env.key ?? ""} placeholder="~/.ssh/id_ed25519" onChange={(e) => set({ key: e.target.value || null })} />
              <button type="button" className="btn" onClick={async () => { const k = await pickKey(); if (k) set({ key: k }); }} title={t("envs.pickKey")} aria-label={t("envs.pickKey")}><KeyRound size={15} /></button>
            </div>
          </Field>
          <Field label={t("envs.notes")}><input className="input" value={env.notes ?? ""} onChange={(e) => set({ notes: e.target.value || null })} /></Field>
        </div>
        {error && <Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{error}</span></Notice>}
        <div className="row">
          <button type="submit" className="btn primary" disabled={!valid || saving}>{saving ? <Spinner /> : <PlugZap size={15} />}{t("envs.saveTest")}</button>
          <button type="button" className="btn ghost" onClick={onCancel}>{t("common.cancel")}</button>
        </div>
      </div>
    </form>
  );
}

function CloudCard({ id, title, hasKey, masked, load, onTrain }: {
  id: "runpod" | "vast"; title: string; hasKey?: boolean; masked?: string; load: () => Promise<{ gpus: CloudGpu[]; balance: number }>; onTrain: (id: string) => void;
}) {
  const t = useT();
  const go = useStore((s) => s.go);
  const defaultEnv = useStore((s) => s.defaultEnv);
  const [data, setData] = useState<{ gpus: CloudGpu[]; balance: number } | null>(null);
  const [open, setOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  useEffect(() => {
    if (!hasKey) return;
    setLoading(true);
    load().then(setData).catch((e) => setError(String(e))).finally(() => setLoading(false));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [hasKey]);
  const cheapest = data?.gpus.length ? [...data.gpus].sort((a, b) => a.price_hour - b.price_hour) : [];
  return (
    <div className={`env-card ${defaultEnv === id ? "default" : ""}`}>
      <div className="head">
        <div className="stack tight">
          <span className="name"><Cloud size={16} />{title}</span>
          <span className="addr">{hasKey ? masked : t("envs.keyMissing")}</span>
        </div>
        {hasKey == null ? <Spinner /> : !hasKey ? <Badge tone="warn">{t("envs.keyMissing")}</Badge>
          : data ? <Badge tone="cost">{t("compute.balance")}: {f.money(data.balance)}</Badge> : loading ? <Spinner /> : null}
      </div>
      {!hasKey && <span className="small muted">{t("compute.needKey", { p: title })}</span>}
      {error && <span className="meta">{error}</span>}
      {cheapest.length > 0 && <span className="small">{t("envs.from", { p: f.money(cheapest[0].price_hour) })} · {cheapest.length} GPU</span>}
      {open && cheapest.length > 0 && (
        <div className="price-list">
          {cheapest.slice(0, 6).map((g) => (
            <div className="row" key={g.offer_id ?? g.id}>
              <span className="grow">{g.name}{g.location ? <span className="muted"> · {g.location}</span> : null}</span>
              <span className="mono">{f.num(g.memory_gb, 0)} GB</span>
              <span className="mono" style={{ minWidth: 70, textAlign: "right" }}>{f.money(g.price_hour)}/h</span>
            </div>
          ))}
        </div>
      )}
      <div className="actions">
        {hasKey ? <button className="btn small primary" onClick={() => onTrain(id)}><Rocket size={14} />{t("envs.use")}</button>
          : <button className="btn small primary" onClick={() => go("settings")}><KeyRound size={14} />{t("envs.addKey")}</button>}
        {cheapest.length > 0 && <button className="btn small" onClick={() => setOpen(!open)}>{open ? t("envs.hidePrices") : t("envs.prices")}</button>}
        <DefaultButton id={id} />
      </div>
    </div>
  );
}
