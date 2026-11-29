import { useEffect, useState } from "react";
import { Copy, ExternalLink, KeyRound } from "lucide-react";
import { api, openExternal } from "../lib/api";
import { useT, type Key } from "../lib/i18n";
import { useStore } from "../lib/store";
import { Badge, Field, Notice, Panel, Segmented } from "../components/ui";

const KEYS: { name: string; label: Key; help?: Key; url: string }[] = [
  { name: "hf_token", label: "set.hf", help: "set.hfHelp", url: "https://huggingface.co/settings/tokens" },
  { name: "runpod_api_key", label: "set.runpod", url: "https://www.runpod.io/console/user/settings" },
  { name: "vast_api_key", label: "set.vast", url: "https://cloud.vast.ai/manage-keys/" },
];

export function Settings() {
  const t = useT();
  const { theme, setTheme, lang, setLang, mode, setMode } = useStore();
  const [status, setStatus] = useState<Record<string, { set: boolean; masked?: string; error?: string }>>({});
  const [values, setValues] = useState<Record<string, string>>({});
  const [publicKey, setPublicKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const refresh = () => api.secretsStatus().then(setStatus).catch((e) => setError(String(e)));
  useEffect(() => { refresh(); }, []);

  const save = async (name: string) => {
    setError(null);
    try {
      await api.secretSet(name, values[name] ?? "");
      setValues((v) => ({ ...v, [name]: "" }));
      refresh();
    } catch (e) {
      setError(String(e));
    }
  };

  return (
    <div className="page fade-in">
      <div className="page-head"><div className="stack tight"><span className="eyebrow">Kervyn Easy Training</span><h1>{t("set.title")}</h1></div></div>
      {error && <Notice tone="danger">{error}</Notice>}
      <Panel title={t("set.keys")} hint={t("set.keysHelp")}>
        <div className="stack loose">
          {KEYS.map((key) => (
            <Field key={key.name} label={<span className="row">{t(key.label)} {status[key.name]?.set && <Badge tone="ok">{t("set.saved")} · {status[key.name]?.masked}</Badge>}</span>}
              help={key.help ? t(key.help) : undefined}>
              <div className="row">
                <input className="input mono" type="password" autoComplete="off" value={values[key.name] ?? ""} placeholder={status[key.name]?.set ? "••••••••" : ""}
                  onChange={(e) => setValues((v) => ({ ...v, [key.name]: e.target.value }))} onKeyDown={(e) => e.key === "Enter" && save(key.name)} />
                <button className="btn primary" disabled={!values[key.name]} onClick={() => save(key.name)}>{t("set.save")}</button>
                {status[key.name]?.set && <button className="btn" onClick={() => api.secretDelete(key.name).then(refresh)}>{t("set.remove")}</button>}
                <button className="btn ghost" title={key.url} onClick={() => openExternal(key.url)}><ExternalLink size={14} /></button>
              </div>
            </Field>
          ))}
        </div>
      </Panel>
      <Panel title={t("set.cloudKey")} hint={t("set.cloudKeyHelp")}>
        {publicKey ? (
          <div className="row">
            <code className="console grow" style={{ maxHeight: 60 }}>{publicKey}</code>
            <button className="btn" onClick={() => navigator.clipboard?.writeText(publicKey)}><Copy size={14} />{t("common.copy")}</button>
          </div>
        ) : <button className="btn" onClick={() => api.cloudPublicKey().then(setPublicKey).catch((e) => setError(String(e)))}><KeyRound size={14} />Ver clave pública</button>}
      </Panel>
      <Panel title={t("set.appearance")}>
        <div className="grid two">
          <Field label={t("set.theme")}>
            <Segmented value={theme} onChange={setTheme} options={[{ value: "auto", label: t("set.auto") }, { value: "light", label: t("set.paper") }, { value: "dark", label: t("set.carbon") }]} />
          </Field>
          <Field label={t("set.lang")}>
            <Segmented value={lang} onChange={setLang} options={[{ value: "es", label: "Español" }, { value: "en", label: "English" }]} />
          </Field>
          <Field label={t("set.mode")} help={t(mode === "simple" ? "mode.simpleHelp" : "mode.advancedHelp")}>
            <Segmented value={mode} onChange={setMode} options={[{ value: "simple", label: t("mode.simple") }, { value: "advanced", label: t("mode.advanced") }]} />
          </Field>
        </div>
      </Panel>
    </div>
  );
}
