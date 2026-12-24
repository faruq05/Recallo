import { useEffect, useMemo, useState } from "react";
import { ArrowLeft, ArrowRight, Pencil, PlugZap, Plus, Trash2, X } from "lucide-react";
import Loaded from "../../components/Loaded";
import IconButton from "../../components/IconButton";
import { useFeedback } from "../../context/FeedbackContext";
import { useLoad } from "../../lib/useLoad";
import { count, ms, toNumber, usd } from "../format";
import { FormModal, Health, PageHead, Switch, Table } from "../parts";
import { adminApi, useAction, useAdmin } from "../session";

const load = () => adminApi("/providers");
const move = (list, from, to) => { const next = [...list]; next.splice(to, 0, ...next.splice(from, 1)); return next; };

function ModelForm({ old, providers, busy, run, onClose }) {
  const [form, setForm] = useState({ provider_id: providers[0].id, name: "", ...old, paid: old?.paid ?? false, input_price: old?.input_price || "", output_price: old?.output_price || "" });
  const [offered, setOffered] = useState([]);
  const { me } = useAdmin();
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const submit = async () => {
    const body = { paid: form.paid, input_price: toNumber(form.input_price), output_price: toNumber(form.output_price) };
    const done = old ? await run(`/models/${old.id}`, { method: "PUT", body }, "Model saved.")
      : await run("/models", { method: "POST", body: { ...body, provider_id: form.provider_id, name: form.name } }, "Model added. Choose where to use it below.");
    if (done) onClose();
  };
  const ask = async () => { const result = await run(`/providers/${form.provider_id}/test`, { method: "POST" }); setOffered(result?.models ?? []); };
  return (
    <FormModal title={old ? old.name : "Add a model"} action={old ? "Save" : "Add model"} busy={busy} onClose={onClose} onSubmit={submit}>
      {!old && (
        <>
          <label className="field"><span>Provider</span>
            <select className="form-select" value={form.provider_id} onChange={(e) => { set("provider_id")(e); setOffered([]); }}>
              {providers.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select></label>
          <label className="field"><span>Model name</span>
            <input className="form-control" required maxLength={120} list="offered-models" placeholder="The exact name in the provider’s API" value={form.name} onChange={set("name")} />
            <datalist id="offered-models">{offered.map((name) => <option key={name} value={name} />)}</datalist></label>
          {me.can.keys && <button type="button" className="text-link small" onClick={ask} disabled={busy}>{offered.length ? `${offered.length} names found. Type to search them.` : "Ask the provider for its list of names"}</button>}
        </>
      )}
      <label className="check"><input type="checkbox" checked={form.paid} onChange={(e) => setForm((f) => ({ ...f, paid: e.target.checked }))} />
        <span>This is a paid model<br /><span className="small muted">Only used when paid models are allowed, and never past the spend caps.</span></span></label>
      <div className="pair">
        {[["input_price", "Input price"], ["output_price", "Output price"]].map(([key, label]) => (
          <label key={key} className="field"><span>{label}</span>
            <input className="form-control" type="number" min={0} step="any" placeholder="0" value={form[key]} onChange={set(key)} /></label>
        ))}
      </div>
      <p className="small muted">US dollars per million tokens, from the provider’s price list. Recallo uses them to estimate costs and to apply the spend caps.</p>
    </FormModal>
  );
}

function RouteRow({ feature, ids, models, disabled, onChange }) {
  const left = Object.values(models).filter((m) => !ids.includes(m.id));
  return (
    <li className="route">
      <div><strong>{feature.label}</strong>{!ids.length && <p className="small muted">Follows the provider order</p>}</div>
      <div className="route-steps">
        {ids.filter((id) => models[id]).map((id, i, shown) => (
          <span key={id} className={`route-step ${i ? "" : "first"}`} title={models[id].usable ? undefined : "Turned off, so it is skipped"}>
            <span className="small muted">{i ? i + 1 : "Main"}</span>&nbsp;
            <span className="mono" style={models[id].usable ? undefined : { textDecoration: "line-through" }}>{models[id].name}</span>
            {!disabled && (
              <>
                <IconButton label={`Move ${models[id].name} earlier`} disabled={!i} onClick={() => onChange(move(shown, i, i - 1))}><ArrowLeft size={14} /></IconButton>
                <IconButton label={`Move ${models[id].name} later`} disabled={i === shown.length - 1} onClick={() => onChange(move(shown, i, i + 1))}><ArrowRight size={14} /></IconButton>
                <IconButton label={`Remove ${models[id].name}`} onClick={() => onChange(shown.filter((x) => x !== id))}><X size={14} /></IconButton>
              </>
            )}
          </span>
        ))}
        {!disabled && left.length > 0 && (
          <select className="form-select" aria-label={`Add a model for ${feature.label}`} value="" onChange={(e) => onChange([...ids, e.target.value])}>
            <option value="" disabled>{ids.length ? "Add a fallback" : "Choose a main model"}</option>
            {left.map((m) => <option key={m.id} value={m.id}>{m.provider}: {m.name}</option>)}
          </select>
        )}
      </div>
    </li>
  );
}

export default function Models() {
  const { me } = useAdmin();
  const { confirm, notify } = useFeedback();
  const state = useLoad(load);
  const { busy, run } = useAction(state.reload);
  const [open, setOpen] = useState(null); // "new" or a model
  const [draft, setDraft] = useState(null);
  const can = me.can.models;
  const { data } = state;

  const saved = useMemo(() => data && {
    provider_ids: data.providers.map((p) => p.id), routes: Object.fromEntries(data.features.map((f) => [f.key, f.model_ids])),
    auto_fallback: data.settings.auto_fallback, paid_models: data.settings.paid_models,
  }, [data]);
  const now = draft ?? saved;
  const changed = draft && JSON.stringify(draft) !== JSON.stringify(saved);
  const edit = (values) => setDraft({ ...now, ...values });

  useEffect(() => {
    if (!changed) return;
    const warn = (e) => e.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [changed]);

  const save = async () => { if (await run("/routing", { method: "PUT", body: now }, "Saved. It applies from the next request.")) setDraft(null); };
  const test = async (model) => {
    const result = await run(`/models/${model.id}/test`, { method: "POST" });
    if (result) notify(`${model.name}: ${result.message}${result.ok ? ` (${ms(result.latency_ms)})` : ""}`, result.ok ? "success" : "danger");
  };
  const remove = async (model) => {
    if (await confirm(`Delete ${model.name}? Features that use it move to their next model.`)) {
      if (await run(`/models/${model.id}`, { method: "DELETE" }, "Model deleted.")) setDraft(null);
    }
  };

  return (
    <>
      <PageHead title="Models & Routing" text="Which model answers each feature, and who takes over when it is limited or down.">
        {can && <button type="button" className="btn btn-cs" disabled={!data} onClick={() => setOpen("new")}><Plus size={18} />Add model</button>}
      </PageHead>
      <Loaded state={state} label="Loading models">
        {({ providers, features }) => {
          const models = Object.fromEntries(providers.flatMap((p) => p.models.map((m) => [m.id, { ...m, provider: p.name, usable: m.enabled && p.enabled }])));
          const byId = Object.fromEntries(providers.map((p) => [p.id, p]));
          return (
            <div className="stack" style={{ gap: "1.25rem" }}>
              <div className="admin-halves">
                <section className="panel option-line">
                  <div><h2 className="panel-title">Automatic fallback</h2><p className="small muted">Try the next model when one is limited, down or refused.</p></div>
                  <Switch label="Automatic fallback" checked={now.auto_fallback} disabled={!can} onChange={(auto_fallback) => edit({ auto_fallback })} />
                </section>
                <section className="panel option-line">
                  <div><h2 className="panel-title">Paid models</h2><p className="small muted">Who may be answered by models marked as paid.</p></div>
                  <select className="form-select" style={{ width: "auto" }} aria-label="Who may use paid models" value={now.paid_models} disabled={!can} onChange={(e) => edit({ paid_models: e.target.value })}>
                    <option value="off">Nobody</option><option value="premium">Premium students</option><option value="all">Everyone</option>
                  </select>
                </section>
              </div>

              <section className="panel">
                <div className="panel-head"><h2 className="panel-title">Models for each feature</h2><p className="small muted">The main model is asked first, then its fallbacks. After those, any other model that is on, in provider order.</p></div>
                <ul>
                  {features.map((f) => <RouteRow key={f.key} feature={f} ids={now.routes[f.key]} models={models} disabled={!can} onChange={(ids) => edit({ routes: { ...now.routes, [f.key]: ids } })} />)}
                </ul>
              </section>

              <section className="panel">
                <div className="panel-head"><h2 className="panel-title">Provider order</h2><p className="small muted">Used after a feature’s own models, and for features without any.</p></div>
                <ol className="provider-order">
                  {now.provider_ids.filter((id) => byId[id]).map((id, i, shown) => (
                    <li key={id}>
                      <span className="row-flex between"><span className={`chip ${i ? "" : "gold"}`}>{i ? `Choice ${i + 1}` : "First choice"}</span>
                        {can && <span><IconButton label={`Move ${byId[id].name} earlier`} disabled={!i} onClick={() => edit({ provider_ids: move(shown, i, i - 1) })}><ArrowLeft size={16} /></IconButton>
                          <IconButton label={`Move ${byId[id].name} later`} disabled={i === shown.length - 1} onClick={() => edit({ provider_ids: move(shown, i, i + 1) })}><ArrowRight size={16} /></IconButton></span>}
                      </span>
                      <strong>{byId[id].name}</strong>
                      <span><Health health={byId[id].health} /></span>
                    </li>
                  ))}
                </ol>
              </section>

              {changed && (
                <div className="save-bar pop" role="status"><span>You have changes that are not saved.</span>
                  <span className="row-flex"><button type="button" className="btn btn-ghost btn-sm" onClick={() => setDraft(null)}>Discard</button>
                    <button type="button" className="btn btn-cs btn-sm" disabled={busy} onClick={save}>{busy ? "Saving…" : "Save changes"}</button></span></div>
              )}

              <Table label="Models" head={["Model", "Provider", "Price per million tokens", "Left today", "On", ""]}>
                {providers.flatMap((p) => p.models.map((m) => (
                  <tr key={m.id}>
                    <td className="mono">{m.name}</td>
                    <td className="nowrap">{p.name}</td>
                    <td className="nowrap">{m.paid && <span className="chip gold">Paid</span>} {m.input_price || m.output_price ? `${usd(m.input_price)} in, ${usd(m.output_price)} out` : m.paid ? "No price set" : "Free"}</td>
                    <td className="nowrap muted">{m.quota?.limit_requests ? `${count(m.quota.remaining_requests)} of ${count(m.quota.limit_requests)}` : "Not reported"}</td>
                    <td><Switch label={`Use ${m.name}`} checked={m.enabled} disabled={!can || busy} onChange={(enabled) => run(`/models/${m.id}`, { method: "PUT", body: { enabled } }, `${m.name} is ${enabled ? "on" : "off"}.`)} /></td>
                    <td>{can && <div className="actions">
                      <IconButton label={`Test ${m.name}`} disabled={busy} onClick={() => test(m)}><PlugZap size={17} /></IconButton>
                      <IconButton label={`Edit ${m.name}`} onClick={() => setOpen(m)}><Pencil size={16} /></IconButton>
                      <IconButton label={`Delete ${m.name}`} className="danger" disabled={busy} onClick={() => remove(m)}><Trash2 size={17} /></IconButton>
                    </div>}</td>
                  </tr>
                )))}
              </Table>
            </div>
          );
        }}
      </Loaded>
      {open && <ModelForm old={open === "new" ? null : open} providers={data.providers} busy={busy} run={run} onClose={() => setOpen(null)} />}
    </>
  );
}
