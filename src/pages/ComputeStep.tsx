import { useEffect, useState } from "react";
import { Cloud, KeyRound, Monitor, PlugZap, RefreshCw, Save, Server, Settings2 } from "lucide-react";
import { api, pickKey } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { estimateVram, fit, targetFor } from "../lib/presets";
import { useEstimate } from "../lib/estimate";
import * as f from "../lib/format";
import type { CloudGpu, RemoteInfo, SshEnv, Target } from "../lib/types";
import { Badge, Field, Leader, Notice, NumberInput, Panel, Segmented, Spinner, Toggle } from "../components/ui";
import { serverState } from "./Environments";

type Kind = Target["kind"];

/** Las GPU más baratas en las que cabe el entrenamiento (con holgura primero; si no hay, las justas). */
export function recommendGpus(gpus: CloudGpu[], need: number | null, count = 3): CloudGpu[] {
  const usable = gpus.filter((g) => g.availability?.toUpperCase() !== "NONE");
  const ok = usable.filter((g) => fit(need, g.memory_gb) === "ok" || fit(need, g.memory_gb) === "unknown");
  const tight = usable.filter((g) => fit(need, g.memory_gb) === "tight");
  return [...(ok.length ? ok : tight)].sort((a, b) => a.price_hour - b.price_hour || b.memory_gb - a.memory_gb).slice(0, count);
}

export function ComputeStep() {
  const t = useT();
  const { draft, edit, system, engine, model, go, envs } = useStore();
  const target = draft.target;
  const setTarget = (next: Target) => edit((d) => ({ ...d, target: next }));
  const need = estimateVram(model?.params ?? null, draft.task, draft.method, draft.train, draft.lora.r)?.total ?? null;

  const choose = (kind: Kind) => {
    if (kind === target.kind && !(kind === "ssh" && target.kind === "ssh" && target.env_id)) return;
    if (kind === "local") setTarget({ kind: "local" });
    if (kind === "ssh") setTarget({ kind: "ssh", host: "", port: 22, user: "root", key: null, memory_gb: null, env_id: null, name: null });
    if (kind === "runpod" || kind === "vast") setTarget(targetFor(kind, envs));
  };

  const savedOn = (env: SshEnv) => target.kind === "ssh" && target.env_id === env.id;
  const otherOn = target.kind === "ssh" && !target.env_id;

  return (
    <div className="stack loose">
      <Panel title={t("compute.where")} actions={<button className="btn small ghost" onClick={() => go("envs")}><Settings2 size={14} />{t("compute.manage")}</button>}>
        <div className="choices">
          <button className={`choice ${target.kind === "local" ? "on" : ""}`} onClick={() => choose("local")} aria-pressed={target.kind === "local"}>
            <span className="title"><Monitor size={17} />{t("compute.local")}</span>
            <span className="desc">{t("compute.local.d")}</span>
            {system && <span className="row">{system.gpus[0] ? <Badge tone="ink">{system.gpus[0].name.replace("NVIDIA ", "")} · {f.gb(system.gpus[0].memory_gb, 0)}</Badge> : <Badge tone="warn">CPU</Badge>}</span>}
          </button>
          {envs.map((env) => {
            const state = serverState(env);
            const gpu = env.probe?.gpus[0];
            return (
              <button key={env.id} className={`choice ${savedOn(env) ? "on" : ""}`} aria-pressed={savedOn(env)} onClick={() => setTarget(targetFor(`ssh:${env.id}`, envs))}>
                <span className="title"><Server size={17} />{env.name}</span>
                <span className="desc mono small">{env.user}@{env.host}{env.port !== 22 ? `:${env.port}` : ""}</span>
                <span className="row wrap">
                  {gpu ? <Badge tone="ink">{gpu.name.replace("NVIDIA ", "")}{env.probe!.gpus.length > 1 ? ` × ${env.probe!.gpus.length}` : ""} · {f.gb(gpu.memory_gb, 0)}</Badge> : null}
                  {state === "down" && <Badge tone="danger">{t("envs.unreachable")}</Badge>}
                  {state === "untested" && <Badge>{t("compute.untested")}</Badge>}
                  {gpu && need && fit(need, gpu.memory_gb) === "no" && <Badge tone="danger">{t("compute.small")}</Badge>}
                </span>
              </button>
            );
          })}
          <button className={`choice ${otherOn ? "on" : ""}`} onClick={() => choose("ssh")} aria-pressed={otherOn}>
            <span className="title"><Server size={17} />{envs.length ? t("compute.otherSsh") : t("compute.ssh")}</span>
            <span className="desc">{envs.length ? t("compute.otherSsh.d") : t("compute.ssh.d")}</span>
          </button>
          {(["runpod", "vast"] as const).map((kind) => (
            <button key={kind} className={`choice ${target.kind === kind ? "on" : ""}`} onClick={() => choose(kind)} aria-pressed={target.kind === kind}>
              <span className="title"><Cloud size={17} />{t(`compute.${kind}` as const)}</span>
              <span className="desc">{t(`compute.${kind}.d` as const)}</span>
            </button>
          ))}
        </div>
      </Panel>

      {target.kind === "local" && (
        <Panel>
          <div className="stack">
            {!engine?.ready && (
              <Notice tone="warn">
                <div className="row between wrap">
                  <span>{t("home.engineHelp")}</span>
                  <button className="btn small" onClick={() => go("home")}>{t("home.engineSetup")}</button>
                </div>
              </Notice>
            )}
            {!system?.gpus.length && <Notice tone="warn">{t("home.noGpu")}</Notice>}
            {system?.gpus[0] && need && <FitLine need={need} have={system.gpus[0].memory_gb} />}
          </div>
        </Panel>
      )}

      {target.kind === "ssh" && target.env_id && <SavedServerPanel target={target} need={need} />}
      {target.kind === "ssh" && !target.env_id && <SshPanel target={target} setTarget={setTarget} need={need} />}
      {target.kind === "runpod" && <RunpodPanel target={target} setTarget={setTarget} need={need} />}
      {target.kind === "vast" && <VastPanel target={target} setTarget={setTarget} need={need} />}
    </div>
  );
}

function FitLine({ need, have }: { need: number; have: number }) {
  const t = useT();
  const status = fit(need, have);
  return (
    <div className="row">
      <span className="small">{t("train.memory")}: <strong className="mono">≈ {f.gb(need)}</strong> {t("train.memoryOf", { gb: f.gb(have, 0) })}</span>
      {status === "ok" && <Badge tone="ok">{t("train.fitOk")}</Badge>}
      {status === "tight" && <Badge tone="warn">{t("train.fitTight")}</Badge>}
      {status === "no" && <Badge tone="danger">{t("train.fitNo")}</Badge>}
    </div>
  );
}

/** Un servidor de «Entornos»: lo que se sabe de él y una prueba rápida antes de lanzar. */
function SavedServerPanel({ target, need }: { target: Extract<Target, { kind: "ssh" }>; need: number | null }) {
  const t = useT();
  const { envs, setEnvs } = useStore();
  const env = envs.find((e) => e.id === target.env_id);
  const [testing, setTesting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  if (!env) return null;
  const test = async () => {
    setTesting(true);
    setError(null);
    try {
      const updated = await api.envCheck(env.id);
      setEnvs(useStore.getState().envs.map((e) => (e.id === env.id ? updated : e)));
    } catch (e) {
      setError(String(e));
    } finally {
      setTesting(false);
    }
  };
  const state = serverState(env);
  return (
    <Panel title={<span className="row"><Server size={17} />{env.name}</span>} actions={
      <button className="btn small" disabled={testing} onClick={test}>{testing ? <Spinner size={14} /> : <PlugZap size={14} />}{t("compute.test")}</button>
    }>
      <div className="stack">
        <div className="leaders">
          <Leader k={t("compute.host")} v={`${env.user}@${env.host}:${env.port}`} />
          <Leader k={t("compute.key")} v={env.key ?? "~/.ssh"} />
          <Leader k={t("envs.test")} v={env.checked ? f.when(env.checked) : t("envs.never")} />
        </div>
        {env.probe?.gpus.map((g, i) => <div className="row" key={i}><strong className="grow">{g.name}</strong><Badge tone="ink">{f.gb(g.memory_gb, 0)}</Badge>{g.cuda && <Badge>CUDA {g.cuda}</Badge>}</div>)}
        {state === "down" && <Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{env.probe?.message}</span></Notice>}
        {state === "nogpu" && <Notice tone="warn">{t("envs.noGpu")}</Notice>}
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {need && env.probe?.gpus[0] && <FitLine need={need} have={env.probe.gpus[0].memory_gb} />}
      </div>
    </Panel>
  );
}

function SshPanel({ target, setTarget, need }: { target: Extract<Target, { kind: "ssh" }>; setTarget: (t: Target) => void; need: number | null }) {
  const t = useT();
  const { setEnvs } = useStore();
  const [info, setInfo] = useState<RemoteInfo | null>(null);
  const [testing, setTesting] = useState(false);
  const [name, setName] = useState("");
  const test = async () => {
    setTesting(true);
    try {
      const result = await api.sshProbe(target.host.trim(), target.port, target.user.trim(), target.key);
      setInfo(result);
      setTarget({ ...target, memory_gb: result.gpus[0]?.memory_gb ?? null });
    } catch (e) {
      setInfo({ ok: false, message: String(e), gpus: [], os: null, python: null, disk: null });
    } finally {
      setTesting(false);
    }
  };
  /** Guarda el servidor en «Entornos» con lo que se acaba de ver, y el borrador pasa a usarlo. */
  const keep = async () => {
    const saved = await api.envSave({ id: "", name: name.trim() || target.host.trim(), host: target.host.trim(), port: target.port, user: target.user.trim(),
      key: target.key, notes: null, probe: info, checked: info ? new Date().toISOString() : null, created: null });
    const all = await api.envList();
    setEnvs(all);
    setTarget(targetFor(`ssh:${saved.id}`, all));
  };
  return (
    <Panel title={t("compute.ssh")}>
      <div className="stack">
        <div className="grid" style={{ gridTemplateColumns: "minmax(0, 2fr) 90px minmax(0, 1fr)" }}>
          <Field label={t("compute.host")}><input className="input mono" placeholder="gpu.miempresa.com" value={target.host} onChange={(e) => setTarget({ ...target, host: e.target.value })} /></Field>
          <Field label={t("compute.port")}><NumberInput value={target.port} onChange={(v) => setTarget({ ...target, port: Math.round(v ?? 22) })} /></Field>
          <Field label={t("compute.user")}><input className="input mono" value={target.user} onChange={(e) => setTarget({ ...target, user: e.target.value })} /></Field>
        </div>
        <Field label={t("compute.key")}>
          <div className="row">
            <input className="input mono" value={target.key ?? ""} placeholder="~/.ssh/id_ed25519" onChange={(e) => setTarget({ ...target, key: e.target.value || null })} />
            <button className="btn" onClick={async () => { const k = await pickKey(); if (k) setTarget({ ...target, key: k }); }} aria-label={t("compute.key")}><KeyRound size={15} /></button>
          </div>
        </Field>
        <div className="row">
          <button className="btn primary" disabled={!target.host || testing} onClick={test}>{testing ? <Spinner /> : <PlugZap size={15} />}{t("compute.test")}</button>
          {info && <Badge tone={info.ok ? "ok" : "danger"}>{info.ok ? "OK" : "✕"}</Badge>}
        </div>
        {info && !info.ok && <Notice tone="danger"><span className="small mono" style={{ whiteSpace: "pre-wrap" }}>{info.message}</span></Notice>}
        {info?.ok && (
          <div className="stack tight">
            {info.gpus.map((g, i) => <div className="row" key={i}><strong className="grow">{g.name}</strong><Badge tone="ink">{f.gb(g.memory_gb, 0)}</Badge>{g.cuda && <Badge>CUDA {g.cuda}</Badge>}</div>)}
            {!info.gpus.length && <Notice tone="warn">{info.message}</Notice>}
            <span className="small muted mono">{[info.os, info.python, info.disk].filter(Boolean).join(" · ")}</span>
            {need && info.gpus[0] && <FitLine need={need} have={info.gpus[0].memory_gb} />}
          </div>
        )}
        {target.host.trim() && (
          <div className="row">
            <input className="input" style={{ maxWidth: 280 }} placeholder={t("envs.name")} value={name} onChange={(e) => setName(e.target.value)} />
            <button className="btn" onClick={keep}><Save size={15} />{t("compute.saveEnv")}</button>
          </div>
        )}
      </div>
    </Panel>
  );
}

function useKey(name: string) {
  const [has, setHas] = useState<boolean | null>(null);
  useEffect(() => { api.secretsStatus().then((s) => setHas(!!s[name]?.set)).catch(() => setHas(false)); }, [name]);
  return has;
}

function BudgetFields({ target, setTarget }: { target: Extract<Target, { kind: "runpod" | "vast" }>; setTarget: (t: Target) => void }) {
  const t = useT();
  const advanced = useStore((s) => s.mode === "advanced");
  const hours = target.price_hour ? target.budget_usd / target.price_hour : null;
  const time = useEstimate();
  return (
    <div className="stack">
      <div className="grid three" style={{ alignItems: "end" }}>
        <Field label={t("compute.budget")} help={hours ? `≈ ${f.duration(hours * 3600)} · ${t("compute.budgetHelp")}` : t("compute.budgetHelp")}>
          <NumberInput value={target.budget_usd} min={0.5} step={0.5} onChange={(v) => setTarget({ ...target, budget_usd: Math.max(0.5, v ?? 5) })} />
        </Field>
        {advanced && <Field label={t("compute.disk")}><NumberInput value={target.disk_gb} min={20} onChange={(v) => setTarget({ ...target, disk_gb: Math.max(20, Math.round(v ?? 60)) })} /></Field>}
        {advanced && <Toggle checked={target.keep} onChange={(v) => setTarget({ ...target, keep: v })}>{t("compute.keep")}</Toggle>}
      </div>
      {time?.cost != null && (
        <span className={`small ${time.costHigh != null && time.costHigh > target.budget_usd ? "" : "muted"}`}>
          {t("est.need", { t: f.duration(time.seconds + time.setup), c: `≈ ${f.money(time.cost)}` })}
          {time.costHigh != null && time.costHigh > target.budget_usd && <> {t("est.budgetShort", { cap: f.money(target.budget_usd), high: f.money(time.costHigh) })}</>}
        </span>
      )}
      {advanced && (
        <Field label={t("compute.image")} help={t("compute.imageHelp")}>
          <input className="input mono" value={target.image ?? ""} placeholder="pytorch/pytorch:latest" onChange={(e) => setTarget({ ...target, image: e.target.value.trim() || null })} />
        </Field>
      )}
    </div>
  );
}

/** Modo sencillo: las tres GPU recomendadas como tarjetas; la más barata va elegida de entrada. */
function GpuPicks({ gpus, selected, need, onPick }: { gpus: CloudGpu[]; selected: string; need: number | null; onPick: (g: CloudGpu) => void }) {
  const t = useT();
  const picks = recommendGpus(gpus, need);
  const key = (g: CloudGpu) => (g.offer_id ? String(g.offer_id) : g.id);
  useEffect(() => {
    if (picks.length && !picks.some((g) => key(g) === selected)) onPick(picks[0]);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [gpus, need]);
  if (!picks.length) return <Notice tone="warn">{t("compute.noneFits")}</Notice>;
  return (
    <div className="stack tight">
      <span className="small muted">{t("compute.simpleCloud")}</span>
      <div className="choices">
        {picks.map((g, i) => (
          <button key={key(g)} className={`choice ${key(g) === selected ? "on" : ""}`} aria-pressed={key(g) === selected} onClick={() => onPick(g)}>
            <span className="title">{g.name}{i === 0 && <Badge tone="blue">{t("compute.recommended")}</Badge>}</span>
            <span className="row wrap">
              <Badge tone="ink">{f.num(g.memory_gb, 0)} GB</Badge>
              <Badge tone="cost">{f.money(g.price_hour)}{t("compute.perHour")}</Badge>
              {g.location && <Badge>{g.location}</Badge>}
            </span>
          </button>
        ))}
      </div>
    </div>
  );
}

function GpuTable({ gpus, selected, need, onPick, vast }: { gpus: CloudGpu[]; selected: string; need: number | null; onPick: (g: CloudGpu) => void; vast?: boolean }) {
  const t = useT();
  return (
    <div className="table-wrap" style={{ maxHeight: 340 }}>
      <table className="data">
        <thead>
          <tr>
            <th>{t("common.gpu")}</th><th className="num">VRAM</th><th className="num">USD{t("compute.perHour")}</th>
            {vast ? <><th>{t("compute.region")}</th><th className="num">fiab.</th><th className="num">Mb/s</th></> : <th>disp.</th>}
            <th />
          </tr>
        </thead>
        <tbody>
          {gpus.map((g) => {
            const key = vast ? String(g.offer_id) : g.id;
            const status = fit(need, g.memory_gb);
            return (
              <tr key={key} onClick={() => onPick(g)} style={{ cursor: "pointer", boxShadow: key === selected ? "inset 2px 0 0 var(--accent)" : undefined, fontWeight: key === selected ? 700 : undefined }}>
                <td>{key === selected ? "● " : ""}{g.name}</td>
                <td className="num">{f.num(g.memory_gb, 0)} GB</td>
                <td className="num">{f.num(g.price_hour, 3)}</td>
                {vast ? <><td>{g.location}</td><td className="num">{g.reliability ? `${f.num(g.reliability * 100, 1)} %` : "—"}</td><td className="num">{f.num(g.download_mbps, 0)}</td></>
                  : <td>{g.availability.toLowerCase()}</td>}
                <td>{status === "no" ? <Badge tone="danger">{t("compute.small")}</Badge> : status === "unknown" ? null : <Badge tone={status === "ok" ? "ok" : "warn"}>{t("compute.fits")}</Badge>}</td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

function RunpodPanel({ target, setTarget, need }: { target: Extract<Target, { kind: "runpod" }>; setTarget: (t: Target) => void; need: number | null }) {
  const t = useT();
  const hasKey = useKey("runpod_api_key");
  const { go, mode } = useStore();
  const advanced = mode === "advanced";
  const [region, setRegion] = useState("europe");
  const [gpus, setGpus] = useState<CloudGpu[] | null>(null);
  const [balance, setBalance] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const cloud = advanced ? target.cloud : "SECURE";
  const where = advanced ? region : "europe";
  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setGpus(await api.runpodGpus(cloud, where));
      setBalance(await api.runpodBalance());
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { if (hasKey) load(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [hasKey, cloud, where]);
  const pick = (g: CloudGpu) => setTarget({ ...target, cloud, gpu: g.id, price_hour: g.price_hour, memory_gb: g.memory_gb, data_centers: [] });
  if (hasKey === false) return <Panel><Notice tone="warn"><div className="row between wrap"><span>{t("compute.needKey", { p: "RunPod" })}</span><button className="btn small" onClick={() => go("settings")}>{t("nav.settings")}</button></div></Notice></Panel>;
  return (
    <Panel title="RunPod" actions={<div className="row">{balance != null && <Badge tone="cost">{t("compute.balance")}: {f.money(balance)}</Badge>}
      <button className="btn small" onClick={load} disabled={loading}>{loading ? <Spinner size={14} /> : <RefreshCw size={14} />}{t("compute.refresh")}</button></div>}>
      <div className="stack">
        {advanced && (
          <div className="row wrap">
            <Segmented value={target.cloud} onChange={(c) => setTarget({ ...target, cloud: c, gpu: "" })}
              options={[{ value: "SECURE", label: t("compute.secure") }, { value: "COMMUNITY", label: t("compute.community") }]} />
            <Segmented value={region} onChange={setRegion}
              options={[{ value: "europe", label: t("compute.europe") }, { value: "north_america", label: t("compute.northAmerica") }, { value: "any", label: t("compute.anywhere") }]} />
          </div>
        )}
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {gpus && (advanced ? <GpuTable gpus={gpus} selected={target.gpu} need={need} onPick={pick} /> : <GpuPicks gpus={gpus} selected={target.gpu} need={need} onPick={pick} />)}
        <BudgetFields target={target} setTarget={setTarget} />
      </div>
    </Panel>
  );
}

function VastPanel({ target, setTarget, need }: { target: Extract<Target, { kind: "vast" }>; setTarget: (t: Target) => void; need: number | null }) {
  const t = useT();
  const hasKey = useKey("vast_api_key");
  const { go, mode } = useStore();
  const advanced = mode === "advanced";
  const [region, setRegion] = useState("europe");
  const [maxPrice, setMaxPrice] = useState(1.5);
  const [offers, setOffers] = useState<CloudGpu[] | null>(null);
  const [balance, setBalance] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const where = advanced ? region : "europe";
  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setOffers(await api.vastOffers(Math.max(8, Math.ceil((need ?? 12) * 1.1)), where, advanced ? maxPrice : 3, target.disk_gb));
      setBalance(await api.vastBalance());
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { if (hasKey) load(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [hasKey, where]);
  const pick = (g: CloudGpu) => setTarget({ ...target, offer_id: g.offer_id ?? 0, gpu: g.name, price_hour: g.price_hour, memory_gb: g.memory_gb });
  if (hasKey === false) return <Panel><Notice tone="warn"><div className="row between wrap"><span>{t("compute.needKey", { p: "Vast.ai" })}</span><button className="btn small" onClick={() => go("settings")}>{t("nav.settings")}</button></div></Notice></Panel>;
  return (
    <Panel title="Vast.ai" actions={<div className="row">{balance != null && <Badge tone="cost">{t("compute.balance")}: {f.money(balance)}</Badge>}
      <button className="btn small" onClick={load} disabled={loading}>{loading ? <Spinner size={14} /> : <RefreshCw size={14} />}{t("compute.refresh")}</button></div>}>
      <div className="stack">
        {advanced && (
          <div className="row wrap">
            <Segmented value={region} onChange={setRegion}
              options={[{ value: "europe", label: t("compute.europe") }, { value: "north_america", label: t("compute.northAmerica") }, { value: "any", label: t("compute.anywhere") }]} />
            <span className="small muted">{t("compute.maxPrice")}</span>
            <div style={{ width: 90 }}><NumberInput value={maxPrice} step={0.1} min={0.05} onChange={(v) => setMaxPrice(v ?? 1.5)} /></div>
          </div>
        )}
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {offers && (advanced ? <GpuTable vast gpus={offers} selected={String(target.offer_id)} need={need} onPick={pick} />
          : <GpuPicks gpus={offers} selected={String(target.offer_id)} need={need} onPick={pick} />)}
        <BudgetFields target={target} setTarget={setTarget} />
      </div>
    </Panel>
  );
}
