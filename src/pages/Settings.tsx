import { useEffect, useState, type ReactNode } from "react";
import { Check, Copy, ExternalLink, KeyRound, Trash2 } from "lucide-react";
import { api, openExternal, type GitProvider } from "../lib/api";
import { useT, type Key } from "../lib/i18n";
import { useStore } from "../lib/store";
import { Badge, ConfirmButton, Field, Notice, Panel, Segmented } from "../components/ui";

const KEYS: { name: string; label: Key; help?: Key; url: string }[] = [
  { name: "hf_token", label: "set.hf", help: "set.hfHelp", url: "https://huggingface.co/settings/tokens" },
  { name: "runpod_api_key", label: "set.runpod", help: "set.runpodHelp", url: "https://www.runpod.io/console/user/settings" },
  { name: "vast_api_key", label: "set.vast", help: "set.vastHelp", url: "https://cloud.vast.ai/manage-keys/" },
];

type SecretStatus = Record<string, { set: boolean; masked?: string; error?: string }>;

// Una clave guardada en el llavero: campo, guardar, quitar y enlace para crearla.
function KeyField({ name, label, help, url, status, onChange }: {
  name: string; label: ReactNode; help?: string; url: string;
  status?: SecretStatus[string]; onChange: () => void;
}) {
  const t = useT();
  const [value, setValue] = useState("");
  const [error, setError] = useState<string | null>(null);
  const save = async () => {
    setError(null);
    try {
      await api.secretSet(name, value);
      setValue("");
      onChange();
    } catch (e) {
      setError(String(e));
    }
  };
  return (
    <Field label={<span className="row">{label} {status?.set && <Badge tone="ok">{t("set.saved")} · {status.masked}</Badge>}</span>} help={help}>
      <div className="row wrap">
        <input className="input mono" type="password" autoComplete="off" value={value} placeholder={status?.set ? t("set.replace") : t("set.paste")} style={{ flex: "1 1 240px" }}
          onChange={(e) => setValue(e.target.value)} onKeyDown={(e) => e.key === "Enter" && value && save()} />
        <button className="btn primary" disabled={!value} onClick={save}>{t("set.save")}</button>
        {status?.set && (
          <ConfirmButton className="btn ghost" confirm={<><Trash2 size={14} />{t("set.confirmRemove")}</>}
            onConfirm={() => { setError(null); api.secretDelete(name).then(onChange).catch((e) => setError(String(e))); }}>
            <Trash2 size={14} />{t("set.remove")}
          </ConfirmButton>
        )}
        <button className="btn small ghost" title={url} onClick={() => openExternal(url)}><ExternalLink size={14} />{t("set.getKey")}</button>
      </div>
      {error && <Notice tone="danger"><span className="small mono">{error}</span></Notice>}
      {status?.error && <Notice tone="warn"><span className="small mono">{status.error}</span></Notice>}
    </Field>
  );
}

export function Settings() {
  const t = useT();
  const { theme, setTheme, lang, setLang, mode, setMode, gitlabHost, setGitlabHost } = useStore();
  const [status, setStatus] = useState<SecretStatus>({});
  const [hostDraft, setHostDraft] = useState(gitlabHost);
  const [testing, setTesting] = useState<GitProvider | null>(null);
  const [tests, setTests] = useState<Partial<Record<GitProvider, { who?: string; error?: string }>>>({});
  const [publicKey, setPublicKey] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [copied, setCopied] = useState(false);

  const refresh = () => api.secretsStatus().then((s) => { setStatus(s); setError(null); }).catch((e) => setError(String(e)));
  const copyKey = async () => {
    try {
      await navigator.clipboard.writeText(publicKey!);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch (e) {
      setError(String(e));
    }
  };
  useEffect(() => { refresh(); }, []);

  // Dirección del servidor de GitLab con https:// aunque el usuario escriba solo el nombre.
  const typedHost = gitlabHost.trim();
  const gitlabUrl = (typedHost ? (/^https?:\/\//i.test(typedHost) ? typedHost : `https://${typedHost}`) : "https://gitlab.com").replace(/\/+$/, "");
  const commitHost = () => {
    if (hostDraft.trim() !== gitlabHost) { setGitlabHost(hostDraft); setTests((x) => ({ ...x, gitlab: undefined })); }
  };

  const test = async (provider: GitProvider) => {
    setTesting(provider);
    setTests((x) => ({ ...x, [provider]: undefined }));
    try {
      const who = await api.gitWhoami(provider, provider === "gitlab" ? gitlabHost : null);
      setTests((x) => ({ ...x, [provider]: { who } }));
    } catch (e) {
      setTests((x) => ({ ...x, [provider]: { error: String(e) } }));
    } finally {
      setTesting(null);
    }
  };

  return (
    <div className="page fade-in">
      <div className="page-head"><div className="stack tight"><span className="eyebrow">Kervyn Easy Training</span><h1>{t("set.title")}</h1></div></div>
      {error && <Notice tone="danger">{error}</Notice>}
      <Panel title={t("set.keys")} hint={t("set.keysHelp")}>
        <div className="stack loose">
          {KEYS.map((key) => (
            <KeyField key={key.name} name={key.name} label={t(key.label)} help={key.help ? t(key.help) : undefined} url={key.url}
              status={status[key.name]} onChange={refresh} />
          ))}
        </div>
      </Panel>
      <Panel title={t("set.repos")} hint={t("set.reposHelp")}>
        <div className="stack loose">
          <KeyField name="github_token" label={t("set.github")} url="https://github.com/settings/personal-access-tokens/new"
            status={status.github_token} onChange={refresh} />
          <KeyField name="gitlab_token" label={t("set.gitlab")} url={`${gitlabUrl}/-/user_settings/personal_access_tokens`}
            status={status.gitlab_token} onChange={refresh} />
          <Field label={t("set.gitlabHost")} help={t("set.gitlabHostHelp")}>
            <input className="input mono" value={hostDraft} placeholder="https://gitlab.com" autoComplete="off" spellCheck={false}
              onChange={(e) => setHostDraft(e.target.value)} onBlur={commitHost} onKeyDown={(e) => e.key === "Enter" && commitHost()} />
          </Field>
          {(["github", "gitlab"] as GitProvider[]).filter((p) => status[`${p}_token`]?.set).map((p) => (
            <div key={p} className="row wrap">
              <span className="label">{p === "github" ? "GitHub" : "GitLab"}</span>
              <button className="btn" disabled={testing === p} onClick={() => test(p)}>{t("set.test")}</button>
              {tests[p]?.who && <Badge tone="ok">{t("set.connected", { who: tests[p]!.who! })}</Badge>}
              {tests[p]?.error && <Notice tone="danger">{tests[p]!.error}</Notice>}
            </div>
          ))}
        </div>
      </Panel>
      <Panel title={t("set.cloudKey")} hint={t("set.cloudKeyHelp")}>
        {publicKey ? (
          <div className="row">
            <code className="console grow" style={{ maxHeight: 60 }}>{publicKey}</code>
            <button className="btn" onClick={copyKey}>{copied ? <Check size={14} /> : <Copy size={14} />}{copied ? t("review.copied") : t("common.copy")}</button>
          </div>
        ) : <button className="btn" onClick={() => api.cloudPublicKey().then(setPublicKey).catch((e) => setError(String(e)))}><KeyRound size={14} />{t("set.showKey")}</button>}
      </Panel>
      <Panel title={t("set.appearance")}>
        <div className="grid two">
          <Field label={t("set.theme")}>
            <Segmented label={t("set.theme")} value={theme} onChange={setTheme}options={[{ value: "auto", label: t("set.auto") }, { value: "light", label: t("set.paper") }, { value: "dark", label: t("set.carbon") }]} />
          </Field>
          <Field label={t("set.lang")}>
            <Segmented label={t("set.lang")} value={lang}onChange={setLang} options={[{ value: "es", label: "Español" }, { value: "en", label: "English" }]} />
          </Field>
          <Field label={t("set.mode")} help={t(mode === "simple" ? "mode.simpleHelp" : "mode.advancedHelp")}>
            <Segmented label={t("set.mode")} value={mode}onChange={setMode} options={[{ value: "simple", label: t("mode.simple") }, { value: "advanced", label: t("mode.advanced") }]} />
          </Field>
        </div>
      </Panel>
    </div>
  );
}
