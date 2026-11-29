import { useEffect, useState } from "react";
import { Cloud, KeyRound, Monitor, PlugZap, RefreshCw, Server } from "lucide-react";
import { api, pickKey } from "../lib/api";
import { useT } from "../lib/i18n";
import { useStore } from "../lib/store";
import { estimateVram, fit } from "../lib/presets";
import * as f from "../lib/format";
import type { CloudGpu, RemoteInfo, Target } from "../lib/types";
import { Badge, Field, Notice, NumberInput, Panel, Segmented, Spinner, Toggle } from "../components/ui";

type Kind = Target["kind"];

export function ComputeStep() {
  const t = useT();
  const { draft, edit, system, engine, model, go } = useStore();
  const target = draft.target;
  const setTarget = (next: Target) => edit((d) => ({ ...d, target: next }));
  const need = estimateVram(model?.params ?? null, draft.task, draft.method, draft.train, draft.lora.r)?.total ?? null;

  const choose = (kind: Kind) => {
    if (kind === target.kind) return;
    if (kind === "local") setTarget({ kind: "local" });
    if (kind === "ssh") setTarget({ kind: "ssh", host: "", port: 22, user: "root", key: null, memory_gb: null });
    if (kind === "runpod") setTarget({ kind: "runpod", gpu: "", cloud: "SECURE", data_centers: [], disk_gb: 60, budget_usd: 5, keep: false, image: null, price_hour: null, memory_gb: null });
    if (kind === "vast") setTarget({ kind: "vast", offer_id: 0, gpu: "", price_hour: 0, disk_gb: 60, budget_usd: 5, keep: false, image: null, memory_gb: null });
  };

  const options: { kind: Kind; icon: typeof Monitor }[] = [
    { kind: "local", icon: Monitor }, { kind: "ssh", icon: Server }, { kind: "runpod", icon: Cloud }, { kind: "vast", icon: Cloud },
  ];

  return (
    <div className="stack loose">
      <Panel title={t("compute.where")}>
        <div className="choices">
          {options.map(({ kind, icon: Icon }) => (
            <button key={kind} className={`choice ${target.kind === kind ? "on" : ""}`} onClick={() => choose(kind)} aria-pressed={target.kind === kind}>
              <span className="title"><Icon size={17} />{t(`compute.${kind}` as const)}</span>
              <span className="desc">{t(`compute.${kind}.d` as const)}</span>
              {kind === "local" && system && (
                <span className="row">{system.gpus[0] ? <Badge tone="ink">{system.gpus[0].name.replace("NVIDIA ", "")} · {f.gb(system.gpus[0].memory_gb, 0)}</Badge> : <Badge tone="warn">CPU</Badge>}</span>
              )}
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
            {system?.gpus[0] && need && (
              <FitLine need={need} have={system.gpus[0].memory_gb} />
            )}
          </div>
        </Panel>
      )}

      {target.kind === "ssh" && <SshPanel target={target} setTarget={setTarget} need={need} />}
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

function SshPanel({ target, setTarget, need }: { target: Extract<Target, { kind: "ssh" }>; setTarget: (t: Target) => void; need: number | null }) {
  const t = useT();
  const [info, setInfo] = useState<RemoteInfo | null>(null);
  const [testing, setTesting] = useState(false);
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
            <button className="btn" onClick={async () => { const k = await pickKey(); if (k) setTarget({ ...target, key: k }); }}><KeyRound size={15} /></button>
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
  const hours = target.price_hour ? target.budget_usd / target.price_hour : null;
  return (
    <div className="grid three" style={{ alignItems: "end" }}>
      <Field label={t("compute.disk")}><NumberInput value={target.disk_gb} min={20} onChange={(v) => setTarget({ ...target, disk_gb: Math.max(20, Math.round(v ?? 60)) })} /></Field>
      <Field label={t("compute.budget")} help={hours ? `≈ ${f.duration(hours * 3600)} · ${t("compute.budgetHelp")}` : t("compute.budgetHelp")}>
        <NumberInput value={target.budget_usd} min={0.5} step={0.5} onChange={(v) => setTarget({ ...target, budget_usd: Math.max(0.5, v ?? 5) })} />
      </Field>
      <Toggle checked={target.keep} onChange={(v) => setTarget({ ...target, keep: v })}>{t("compute.keep")}</Toggle>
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
  const { go } = useStore();
  const [region, setRegion] = useState("europe");
  const [gpus, setGpus] = useState<CloudGpu[] | null>(null);
  const [balance, setBalance] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setGpus(await api.runpodGpus(target.cloud, region));
      setBalance(await api.runpodBalance());
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { if (hasKey) load(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [hasKey, target.cloud, region]);
  if (hasKey === false) return <Panel><Notice tone="warn"><div className="row between wrap"><span>{t("compute.needKey", { p: "RunPod" })}</span><button className="btn small" onClick={() => go("settings")}>{t("nav.settings")}</button></div></Notice></Panel>;
  return (
    <Panel title="RunPod" actions={<div className="row">{balance != null && <Badge tone="cost">{t("compute.balance")}: {f.money(balance)}</Badge>}
      <button className="btn small" onClick={load} disabled={loading}>{loading ? <Spinner size={14} /> : <RefreshCw size={14} />}{t("compute.refresh")}</button></div>}>
      <div className="stack">
        <div className="row wrap">
          <Segmented value={target.cloud} onChange={(cloud) => setTarget({ ...target, cloud, gpu: "" })}
            options={[{ value: "SECURE", label: t("compute.secure") }, { value: "COMMUNITY", label: t("compute.community") }]} />
          <Segmented value={region} onChange={setRegion}
            options={[{ value: "europe", label: t("compute.europe") }, { value: "north_america", label: t("compute.northAmerica") }, { value: "any", label: t("compute.anywhere") }]} />
        </div>
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {gpus && <GpuTable gpus={gpus} selected={target.gpu} need={need}
          onPick={(g) => setTarget({ ...target, gpu: g.id, price_hour: g.price_hour, memory_gb: g.memory_gb, data_centers: [] })} />}
        <BudgetFields target={target} setTarget={setTarget} />
      </div>
    </Panel>
  );
}

function VastPanel({ target, setTarget, need }: { target: Extract<Target, { kind: "vast" }>; setTarget: (t: Target) => void; need: number | null }) {
  const t = useT();
  const hasKey = useKey("vast_api_key");
  const { go } = useStore();
  const [region, setRegion] = useState("europe");
  const [maxPrice, setMaxPrice] = useState(1.5);
  const [offers, setOffers] = useState<CloudGpu[] | null>(null);
  const [balance, setBalance] = useState<number | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const load = async () => {
    setLoading(true);
    setError(null);
    try {
      setOffers(await api.vastOffers(Math.max(8, Math.ceil((need ?? 12) * 1.1)), region, maxPrice, target.disk_gb));
      setBalance(await api.vastBalance());
    } catch (e) {
      setError(String(e));
    } finally {
      setLoading(false);
    }
  };
  useEffect(() => { if (hasKey) load(); /* eslint-disable-next-line react-hooks/exhaustive-deps */ }, [hasKey, region]);
  if (hasKey === false) return <Panel><Notice tone="warn"><div className="row between wrap"><span>{t("compute.needKey", { p: "Vast.ai" })}</span><button className="btn small" onClick={() => go("settings")}>{t("nav.settings")}</button></div></Notice></Panel>;
  return (
    <Panel title="Vast.ai" actions={<div className="row">{balance != null && <Badge tone="cost">{t("compute.balance")}: {f.money(balance)}</Badge>}
      <button className="btn small" onClick={load} disabled={loading}>{loading ? <Spinner size={14} /> : <RefreshCw size={14} />}{t("compute.refresh")}</button></div>}>
      <div className="stack">
        <div className="row wrap">
          <Segmented value={region} onChange={setRegion}
            options={[{ value: "europe", label: t("compute.europe") }, { value: "north_america", label: t("compute.northAmerica") }, { value: "any", label: t("compute.anywhere") }]} />
          <span className="small muted">{t("compute.maxPrice")}</span>
          <div style={{ width: 90 }}><NumberInput value={maxPrice} step={0.1} min={0.05} onChange={(v) => setMaxPrice(v ?? 1.5)} /></div>
        </div>
        {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
        {offers && <GpuTable vast gpus={offers} selected={String(target.offer_id)} need={need}
          onPick={(g) => setTarget({ ...target, offer_id: g.offer_id ?? 0, gpu: g.name, price_hour: g.price_hour, memory_gb: g.memory_gb })} />}
        <BudgetFields target={target} setTarget={setTarget} />
      </div>
    </Panel>
  );
}
