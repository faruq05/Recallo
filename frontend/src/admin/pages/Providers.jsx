import { useState } from "react";
import { PlugZap, Plus, SlidersHorizontal, Trash2 } from "lucide-react";
import Loaded from "../../components/Loaded";
import IconButton from "../../components/IconButton";
import { useFeedback } from "../../context/FeedbackContext";
import { useLoad } from "../../lib/useLoad";
import { ago, count, ms, short, toNumber, usd } from "../format";
import { FormModal, Health, PageHead, Password, Switch } from "../parts";
import { adminApi, useAction, useAdmin } from "../session";

const load = () => adminApi("/providers");
const PRESETS = {
  "": ["", ""],
  openai: ["OpenAI", "https://api.openai.com/v1"],
  deepseek: ["DeepSeek", "https://api.deepseek.com/v1"],
  mistral: ["Mistral", "https://api.mistral.ai/v1"],
  together: ["Together AI", "https://api.together.xyz/v1"],
  cerebras: ["Cerebras", "https://api.cerebras.ai/v1"],
};
const LIMITS = [["requests_per_minute", "Requests per minute"], ["requests_per_day", "Requests per day"], ["tokens_per_day", "Tokens per day"]];

function AddProvider({ busy, run, onClose }) {
  const [form, setForm] = useState({ name: "", base_url: "", key: "" });
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const submit = async () => { if (await run("/providers", { method: "POST", body: form }, "Provider added. Now add a model to it.")) onClose(); };
  return (
    <FormModal title="Add a provider" action="Add provider" busy={busy} onClose={onClose} onSubmit={submit}>
      <label className="field"><span>Start from</span>
        <select className="form-select" onChange={(e) => setForm((f) => ({ ...f, name: PRESETS[e.target.value][0], base_url: PRESETS[e.target.value][1] }))}>
          {Object.entries(PRESETS).map(([key, [name]]) => <option key={key} value={key}>{name || "Any OpenAI-compatible provider"}</option>)}
        </select></label>
      <label className="field"><span>Name</span><input className="form-control" required maxLength={60} value={form.name} onChange={set("name")} /></label>
      <label className="field"><span>API address</span>
        <input className="form-control" type="url" required maxLength={300} placeholder="https://api.example.com/v1" value={form.base_url} onChange={set("base_url")} />
        <span className="small muted">The part before /chat/completions.</span></label>
      <Password label="API key (optional, can be added later)" required={false} autoComplete="off" value={form.key} onChange={(key) => setForm((f) => ({ ...f, key }))} />
    </FormModal>
  );
}

function EditProvider({ provider, busy, run, onClose }) {
  const [form, setForm] = useState(() => Object.fromEntries(["name", "base_url", ...LIMITS.map(([key]) => key)].map((key) => [key, provider[key] ?? ""])));
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const submit = async () => {
    const body = Object.fromEntries(LIMITS.map(([key]) => [key, toNumber(form[key])]));
    if (!provider.built_in) Object.assign(body, { name: form.name, base_url: form.base_url });
    if (await run(`/providers/${provider.id}`, { method: "PUT", body }, "Saved. It applies from the next request.")) onClose();
  };
  return (
    <FormModal title={provider.name} action="Save" busy={busy} onClose={onClose} onSubmit={submit}>
      {!provider.built_in && (
        <>
          <label className="field"><span>Name</span><input className="form-control" required maxLength={60} value={form.name} onChange={set("name")} /></label>
          <label className="field"><span>API address</span><input className="form-control" type="url" required value={form.base_url} onChange={set("base_url")} />
            <span className="small muted">Changing the address removes its saved keys, so they cannot be sent somewhere else.</span></label>
        </>
      )}
      <p className="muted">Recallo stops asking this provider when it reaches a limit below, and moves to the next model. Leave a field empty for no limit.</p>
      {LIMITS.map(([key, label]) => (
        <label key={key} className="field"><span>{label}</span>
          <input className="form-control" type="number" min={1} step={1} placeholder="No limit" value={form[key]} onChange={set(key)} /></label>
      ))}
    </FormModal>
  );
}

function ProviderCard({ provider: p, onEdit, reload }) {
  const { me } = useAdmin();
  const { confirm, notify } = useFeedback();
  const { busy, run } = useAction(reload);
  const quota = p.models.find((m) => m.enabled && m.quota?.limit_requests)?.quota;

  const test = async () => {
    const result = await run(`/providers/${p.id}/test`, { method: "POST" });
    if (result) notify(result.ok ? `${p.name} is connected (${ms(result.latency_ms)}).` : `${p.name}: ${result.message}.`, result.ok ? "success" : "danger");
  };
  const toggle = async (enabled) => {
    if (!enabled) {
      const extra = p.slug === "gemini" ? " Topics from PDFs and document chat will stop working, because only Gemini can index documents." : "";
      if (!await confirm(`Turn off ${p.name}? Students' requests will go to the other providers.${extra}`, "Turn off")) return;
    }
    run(`/providers/${p.id}`, { method: "PUT", body: { enabled } }, `${p.name} is ${enabled ? "on" : "off"}.`);
  };
  const remove = async () => {
    if (await confirm(`Delete ${p.name} with its keys and models?`)) run(`/providers/${p.id}`, { method: "DELETE" }, "Provider deleted.");
  };

  return (
    <article className={`panel provider-card ${p.enabled ? "" : "off"}`}>
      <div className="row-flex between" style={{ alignItems: "flex-start" }}>
        <div>
          <div className="provider-name"><h2>{p.name}</h2><Health health={p.health} /></div>
          <p className="small muted mono mt-1">{p.base_url}</p>
        </div>
        <Switch label={`Use ${p.name}`} checked={p.enabled} disabled={!me.can.keys || busy} onChange={toggle} />
      </div>
      {p.health.detail && <p className="note bad small break">{p.health.detail}</p>}
      <dl className="facts">
        <div><dt>API key</dt><dd className="mono">{p.keys.find((k) => k.enabled)?.hint ?? "None"}</dd></div>
        <div><dt>Today</dt><dd>{count(p.today.requests)} requests, {short(p.today.tokens)} tokens</dd></div>
        <div><dt>Remaining today</dt><dd>
          {p.requests_per_day ? `${count(Math.max(0, p.requests_per_day - p.today.requests))} of ${count(p.requests_per_day)} requests`
            : quota ? `${count(quota.remaining_requests)} of ${count(quota.limit_requests)} on the main model`
              : p.last_check?.credit_left != null ? `${usd(p.last_check.credit_left)} credit` : "Not reported"}</dd></div>
        <div><dt>Cost today</dt><dd>{usd(p.today.cost)}</dd></div>
        <div><dt>Limits set here</dt><dd>{LIMITS.filter(([key]) => p[key]).map(([key, label]) => `${short(p[key])} ${label.toLowerCase()}`).join(", ") || "None"}</dd></div>
        <div><dt>Models</dt><dd>{p.models.filter((m) => m.enabled).length} of {p.models.length} on</dd></div>
      </dl>
      <div className="row-flex between wrap">
        <span className="small muted">{p.last_check ? `Tested ${ago(p.last_check.at).toLowerCase()}, ${ms(p.last_check.latency_ms)}` : "Not tested yet"}</span>
        {me.can.keys && (
          <span className="row-flex">
            {!p.built_in && <IconButton label={`Delete ${p.name}`} className="danger" onClick={remove} disabled={busy}><Trash2 size={17} /></IconButton>}
            <button type="button" className="btn btn-ghost btn-sm" onClick={test} disabled={busy || !p.keys.some((k) => k.enabled)}><PlugZap size={16} />{busy ? "Testing…" : "Test connection"}</button>
            <button type="button" className="btn btn-ghost btn-sm" onClick={onEdit}><SlidersHorizontal size={16} />Edit</button>
          </span>
        )}
      </div>
    </article>
  );
}

export default function Providers() {
  const { me } = useAdmin();
  const state = useLoad(load);
  const { busy, run } = useAction(state.reload);
  const [open, setOpen] = useState(null); // "new" or a provider
  return (
    <>
      <PageHead title="AI Providers" text="The services that answer students. Changes apply at once, without a redeploy.">
        {me.can.keys && <button type="button" className="btn btn-cs" onClick={() => setOpen("new")}><Plus size={18} />Add provider</button>}
      </PageHead>
      <Loaded state={state} label="Loading providers">
        {({ providers, embedding_model }) => (
          <div className="stack">
            <div className="admin-halves">{providers.map((p) => <ProviderCard key={p.id} provider={p} reload={state.reload} onEdit={() => setOpen(p)} />)}</div>
            <p className="small muted">Documents are always indexed with Gemini’s {embedding_model}, because saved documents can only be searched with the model that indexed them.</p>
          </div>
        )}
      </Loaded>
      {open === "new" && <AddProvider busy={busy} run={run} onClose={() => setOpen(null)} />}
      {open && open !== "new" && <EditProvider provider={open} busy={busy} run={run} onClose={() => setOpen(null)} />}
    </>
  );
}
