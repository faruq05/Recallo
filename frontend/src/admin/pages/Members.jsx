import { useState } from "react";
import { Copy, KeyRound, Pencil, RefreshCw, Trash2, UserPlus } from "lucide-react";
import Loaded from "../../components/Loaded";
import IconButton from "../../components/IconButton";
import { useFeedback } from "../../context/FeedbackContext";
import { useLoad } from "../../lib/useLoad";
import { ROLES, ago, randomPassword } from "../format";
import { FormModal, PageHead, Password, Segmented, Switch, Table } from "../parts";
import { adminApi, useAction, useAdmin } from "../session";

const load = () => adminApi("/members");

function FirstPassword({ value, onChange, min }) {
  const { notify } = useFeedback();
  const copy = () => navigator.clipboard.writeText(value).then(() => notify("Password copied."), () => notify("Select the password and copy it by hand.", "warning"));
  return (
    <div className="stack" style={{ gap: ".5rem" }}>
      <Password label="First password" visible autoComplete="off" minLength={min} value={value} onChange={onChange} />
      <span className="row-flex wrap">
        <button type="button" className="btn btn-ghost btn-sm" onClick={copy}><Copy size={15} />Copy</button>
        <button type="button" className="btn btn-ghost btn-sm" onClick={() => onChange(randomPassword())}><RefreshCw size={15} />New one</button>
      </span>
      <p className="small muted">Send it to them yourself. They must choose their own password when they sign in, and you cannot see it again here.</p>
    </div>
  );
}

function Access({ form, setForm, permissions }) {
  return (
    <>
      <div className="field"><span>Role</span>
        <span><Segmented label="Role" value={form.role} options={[["admin", "Admin"], ["viewer", "Viewer"]]} onChange={(role) => setForm((f) => ({ ...f, role }))} /></span>
        <span className="small muted">{form.role === "viewer" ? "Can see everything here and change nothing." : "Can see everything here, and change what you allow below."}</span></div>
      {form.role === "admin" && (
        <fieldset className="field"><legend className="small">May change</legend>
          <div className="checks">
            {permissions.map(({ key, label }) => (
              <label key={key} className="check"><input type="checkbox" checked={form.permissions.includes(key)}
                onChange={(e) => setForm((f) => ({ ...f, permissions: e.target.checked ? [...f.permissions, key] : f.permissions.filter((p) => p !== key) }))} />{label}</label>
            ))}
          </div></fieldset>
      )}
    </>
  );
}

function MemberForm({ old, data, busy, run, onClose }) {
  const { notify } = useFeedback();
  const [form, setForm] = useState(() => old ? { name: old.name, role: old.role, permissions: old.permissions }
    : { name: "", email: "", role: "admin", permissions: ["students"], password: randomPassword() });
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));
  const submit = async () => {
    const saved = old ? await run(`/members/${old.user_id}`, { method: "PUT", body: form }, "Saved. It applies at once.")
      : await run("/members", { method: "POST", body: form });
    if (!saved) return;
    if (!old) notify(saved.emailed ? "Admin added. An invitation is on its way." : "Admin added. Send them the address of this page and the password.");
    onClose();
  };
  return (
    <FormModal title={old ? `Change ${old.name}` : "Add an admin"} action={old ? "Save" : "Add admin"} busy={busy} onClose={onClose} onSubmit={submit}>
      <label className="field"><span>Name</span><input className="form-control" required maxLength={80} value={form.name} onChange={set("name")} /></label>
      {!old && <label className="field"><span>Email</span><input className="form-control" type="email" required maxLength={200} value={form.email} onChange={set("email")} />
        <span className="small muted">Admin accounts are separate, so use an email without a student account.</span></label>}
      <Access form={form} setForm={setForm} permissions={data.permissions} />
      {!old && <FirstPassword value={form.password} min={data.min_password} onChange={(password) => setForm((f) => ({ ...f, password }))} />}
    </FormModal>
  );
}

function ResetPassword({ member, min, busy, run, onClose }) {
  const [password, setPassword] = useState(randomPassword);
  const submit = async () => {
    if (await run(`/members/${member.user_id}/password`, { method: "POST", body: { password } }, "Password reset. They are signed out everywhere.")) onClose();
  };
  return (
    <FormModal title={`Reset the password of ${member.name}`} action="Reset password" busy={busy} onClose={onClose} onSubmit={submit}>
      <FirstPassword value={password} min={min} onChange={setPassword} />
    </FormModal>
  );
}

export default function Members() {
  const { me } = useAdmin();
  const { confirm } = useFeedback();
  const state = useLoad(load);
  const { busy, run } = useAction(state.reload);
  const [open, setOpen] = useState(null); // { form: "new" | "edit" | "password", member }
  const can = me.can.members;
  const close = () => setOpen(null);

  const toggle = async (member, active) => {
    if (!active && !await confirm(`Deactivate ${member.name}? They are signed out and cannot sign in.`, "Deactivate")) return;
    run(`/members/${member.user_id}`, { method: "PUT", body: { active } }, active ? "Reactivated." : "Deactivated.");
  };
  const remove = async (member) => {
    if (await confirm(`Delete the admin account of ${member.name}? What they did stays in the activity log.`)) run(`/members/${member.user_id}`, { method: "DELETE" }, "Admin deleted.");
  };

  return (
    <>
      <PageHead title="Admin Members" text={can ? "Who can open this panel, and what they may change." : "Only the Master Admin can change this list."}>
        {can && <button type="button" className="btn btn-cs" disabled={!state.data} onClick={() => setOpen({ form: "new" })}><UserPlus size={18} />Add admin</button>}
      </PageHead>
      <Loaded state={state} label="Loading admins">
        {({ members, permissions }) => (
          <Table label="Admin members" head={["Administrator", "Role", "May change", "Last seen", "Status", ""]}>
            {members.map((m) => (
              <tr key={m.user_id}>
                <td className="break"><strong>{m.name}</strong>{m.user_id === me.user_id && <span className="muted"> (you)</span>}<br /><span className="small muted">{m.email}</span></td>
                <td><span className={`chip ${m.role === "master" ? "gold" : ""}`}>{ROLES[m.role]}</span></td>
                <td>{m.role === "master" ? "Everything" : m.role === "viewer" ? "Nothing, read only"
                  : m.permissions.map((key) => permissions.find((p) => p.key === key)?.label).join(", ") || "Nothing yet"}</td>
                <td className="nowrap muted">{ago(m.last_seen_at)}</td>
                <td>{!m.active ? <span className="chip bad">Deactivated</span> : m.must_change_password ? <span className="chip gold">First password</span> : <span className="chip good">Active</span>}</td>
                <td><div className="actions">
                  {can && m.role !== "master" && (
                    <>
                      <IconButton label={`Change ${m.name}`} onClick={() => setOpen({ form: "edit", member: m })}><Pencil size={16} /></IconButton>
                      <IconButton label={`Reset the password of ${m.name}`} onClick={() => setOpen({ form: "password", member: m })}><KeyRound size={17} /></IconButton>
                      <IconButton label={`Delete ${m.name}`} className="danger" disabled={busy} onClick={() => remove(m)}><Trash2 size={17} /></IconButton>
                      <Switch label={`${m.name} is active`} checked={m.active} disabled={busy} onChange={(on) => toggle(m, on)} />
                    </>
                  )}
                </div></td>
              </tr>
            ))}
          </Table>
        )}
      </Loaded>
      {(open?.form === "new" || open?.form === "edit") && <MemberForm old={open.member} data={state.data} busy={busy} run={run} onClose={close} />}
      {open?.form === "password" && <ResetPassword member={open.member} min={state.data.min_password} busy={busy} run={run} onClose={close} />}
    </>
  );
}
