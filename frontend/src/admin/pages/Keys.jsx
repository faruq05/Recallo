import { useState } from "react";
import { Plus, RefreshCw, ShieldCheck, Trash2 } from "lucide-react";
import Loaded from "../../components/Loaded";
import IconButton from "../../components/IconButton";
import { useFeedback } from "../../context/FeedbackContext";
import { useLoad } from "../../lib/useLoad";
import { date } from "../format";
import { FormModal, PageHead, Password, Switch, Table } from "../parts";
import { adminApi, useAction, useAdmin } from "../session";

const load = () => adminApi("/providers");

function KeyForm({ old, providers, busy, run, onClose }) {
  const [form, setForm] = useState({ provider_id: providers[0].id, name: "", key: "" });
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const submit = async () => {
    const done = old
      ? await run(`/keys/${old.id}`, { method: "PUT", body: { key: form.key } }, "Key replaced. It is used from the next request.")
      : await run("/keys", { method: "POST", body: form }, "Key added. It is used from the next request.");
    if (done) onClose();
  };
  return (
    <FormModal title={old ? `Replace ${old.name}` : "Add an API key"} action={old ? "Replace key" : "Add key"} busy={busy} onClose={onClose} onSubmit={submit}>
      {!old && (
        <>
          <label className="field"><span>Provider</span>
            <select className="form-select" value={form.provider_id} onChange={set("provider_id")}>
              {providers.map((p) => <option key={p.id} value={p.id}>{p.name}</option>)}
            </select></label>
          <label className="field"><span>Name</span><input className="form-control" required maxLength={60} placeholder="Main key" value={form.name} onChange={set("name")} /></label>
        </>
      )}
      <Password label={old ? "New API key" : "API key"} autoComplete="off" spellCheck={false} value={form.key} onChange={(key) => setForm((f) => ({ ...f, key }))} />
      <p className="note"><ShieldCheck size={19} />The key is encrypted before it is saved and is never shown again, to anyone.</p>
    </FormModal>
  );
}

export default function Keys() {
  const { me } = useAdmin();
  const { confirm } = useFeedback();
  const state = useLoad(load);
  const { busy, run } = useAction(state.reload);
  const [open, setOpen] = useState(null); // "new" or a key
  const can = me.can.keys;

  const toggle = (p, key, enabled) => key.from_server
    ? run(`/providers/${p.id}/server-key`, { method: "PUT", body: { enabled } }, enabled ? "Key enabled." : "Key disabled.")
    : run(`/keys/${key.id}`, { method: "PUT", body: { enabled } }, enabled ? "Key enabled." : "Key disabled.");
  const remove = async (key) => {
    if (await confirm(`Delete the key “${key.name}” (${key.hint})? This cannot be undone.`)) run(`/keys/${key.id}`, { method: "DELETE" }, "Key deleted.");
  };

  return (
    <>
      <PageHead title="API Keys" text="Keys are encrypted and never leave the server. Students never see or need one.">
        {can && <button type="button" className="btn btn-cs" disabled={!state.data?.can_save_keys} onClick={() => setOpen("new")}><Plus size={18} />Add API key</button>}
      </PageHead>
      <Loaded state={state} label="Loading keys">
        {({ providers, can_save_keys }) => (
          <div className="stack">
            {!can_save_keys && <p className="note bad">Set ADMIN_ENCRYPTION_KEY on the server and restart it before adding keys here.</p>}
            <Table label="API keys" head={["Key", "Provider", "Ends with", "Added", "Status", ""]}>
              {providers.flatMap((p) => p.keys.map((key) => {
                const rejected = p.health.state === "rejected" && p.keys.filter((k) => k.enabled).length === 1 && key.enabled;
                return (
                  <tr key={`${p.id}${key.id}`}>
                    <td><strong>{key.name}</strong></td>
                    <td>{p.name}</td>
                    <td className="mono nowrap">{key.hint}</td>
                    <td className="nowrap muted">{key.created_at ? date(key.created_at) : "On the server"}</td>
                    <td>{!key.enabled ? <span className="chip">Disabled</span> : !key.readable ? <span className="chip bad">Cannot be read</span>
                      : rejected ? <span className="chip bad">Rejected</span> : <span className="chip good">Enabled</span>}</td>
                    <td><div className="actions">
                      {can && (
                        <>
                          {!key.from_server && <button type="button" className="btn btn-ghost btn-sm" disabled={!can_save_keys} onClick={() => setOpen(key)}><RefreshCw size={15} />Replace</button>}
                          {!key.from_server && <IconButton label={`Delete ${key.name}`} className="danger" disabled={busy} onClick={() => remove(key)}><Trash2 size={17} /></IconButton>}
                          <Switch label={`Use ${key.name} for ${p.name}`} checked={key.enabled} disabled={busy} onChange={(on) => toggle(p, key, on)} />
                        </>
                      )}
                    </div></td>
                  </tr>
                );
              }))}
            </Table>
            <p className="small muted">A provider uses its enabled keys from top to bottom, and moves to the next one when a key is refused or limited. Keys in the server’s settings can be switched off here, but only changed on the server.</p>
          </div>
        )}
      </Loaded>
      {open && <KeyForm old={open === "new" ? null : open} providers={state.data.providers} busy={busy} run={run} onClose={() => setOpen(null)} />}
    </>
  );
}
