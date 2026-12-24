import { useEffect, useState } from "react";
import { useLocation } from "react-router-dom";
import Loaded from "../../components/Loaded";
import { useFeedback } from "../../context/FeedbackContext";
import { useLoad } from "../../lib/useLoad";
import { ROLES, count, toNumber } from "../format";
import { PageHead, Password, Switch } from "../parts";
import { adminApi, useAction, useAdmin } from "../session";

const load = () => adminApi("/limits");
const PLANS = [
  ["free_daily", "Free plan, a day"], ["free_monthly", "Free plan, a month"],
  ["premium_daily", "Premium plan, a day"], ["premium_monthly", "Premium plan, a month"],
  ["anonymous_daily", "Visitor who is not signed in, a day"], ["total_daily", "Everyone together, a day"],
];
const SPENDING = [["daily_spend_cap", "Daily spend cap (USD)"], ["monthly_spend_cap", "Monthly spend cap (USD)"]];

function Limits({ data, onSaved }) {
  const { me } = useAdmin();
  const { busy, run } = useAction();
  const fresh = () => Object.fromEntries([...PLANS, ...SPENDING, ["warn_at"]].map(([key]) => [key, data.values[key] ?? ""]));
  const [form, setForm] = useState(fresh);
  const [off, setOff] = useState(data.values.disabled_features);
  const field = (key, label, props) => (
    <label key={key} className="field"><span>{label}</span>
      <input className="form-control" type="number" min={0} step={1} value={form[key]} onChange={(e) => setForm((f) => ({ ...f, [key]: e.target.value }))}
        placeholder={data.defaults[key] != null ? `${count(data.defaults[key])} (default)` : "No limit"} {...props} /></label>
  );
  const save = async (event) => {
    event.preventDefault();
    const body = { ...Object.fromEntries(Object.entries(form).map(([key, value]) => [key, toNumber(value)])), disabled_features: off };
    const saved = await run("/limits", { method: "PUT", body }, "Saved. It applies from the next request.");
    if (saved) onSaved(saved);
  };
  return (
    <form onSubmit={save}>
      <fieldset className="stack" disabled={!me.can.limits || busy}>
        <section className="panel stack">
          <div><h2 className="panel-title">AI actions allowed</h2><p className="small muted">An action is one thing a student does, such as a chat message, an exam or a mind map. Daily limits start again at midnight UTC. A student can also get limits of their own on the Students page.</p></div>
          <div className="pair">{PLANS.map(([key, label]) => field(key, label))}</div>
        </section>
        <section className="panel stack">
          <div><h2 className="panel-title">Spending and warnings</h2><p className="small muted">When a cap is reached, paid models stop and the free ones keep answering. Costs are estimated from the prices you set for each model.</p></div>
          <div className="pair">
            {SPENDING.map(([key, label]) => field(key, label, { step: "any" }))}
            {field("warn_at", "Warn when a limit is this full (%)", { min: 1, max: 100, required: true })}
          </div>
        </section>
        <section className="panel stack">
          <div><h2 className="panel-title">Features for all students</h2><p className="small muted">Turning one off stops new AI work in it for everyone. Saved work stays readable.</p></div>
          <div className="checks">
            {data.features.map(({ key, label }) => (
              <label key={key} className="check"><input type="checkbox" checked={!off.includes(key)} onChange={(e) => setOff((list) => e.target.checked ? list.filter((k) => k !== key) : [...list, key])} />{label}</label>
            ))}
          </div>
        </section>
        {me.can.limits && <button className="btn btn-cs justify-self-end">{busy ? "Saving…" : "Save limits"}</button>}
      </fieldset>
    </form>
  );
}

function Account() {
  const { me, reloadMe } = useAdmin();
  const { notify } = useFeedback();
  const { busy, run } = useAction();
  const [name, setName] = useState(me.name);
  const [form, setForm] = useState({ current: "", password: "", confirm: "" });
  const field = (key) => ({ value: form[key], onChange: (value) => setForm((f) => ({ ...f, [key]: value })) });
  const rename = async (e) => { e.preventDefault(); if (await run("/me", { method: "PUT", body: { name } }, "Name saved.")) reloadMe(); };
  const change = async (e) => {
    e.preventDefault();
    if (form.password !== form.confirm) return notify("The two new passwords do not match.", "danger");
    if (await run("/me/password", { method: "POST", body: { current: form.current, password: form.password } }, "Password changed.")) setForm({ current: "", password: "", confirm: "" });
  };
  return (
    <section className="panel stack" id="account">
      <div><h2 className="panel-title">Your account</h2><p className="small muted">{me.email}, {ROLES[me.role]}</p></div>
      <form className="row-flex wrap" style={{ alignItems: "flex-end" }} onSubmit={rename}>
        <label className="field" style={{ flex: "1 1 220px" }}><span>Your name</span><input className="form-control" required maxLength={80} value={name} onChange={(e) => setName(e.target.value)} /></label>
        <button className="btn btn-ghost" disabled={busy || name.trim() === me.name}>Save name</button>
      </form>
      <form className="stack" onSubmit={change}>
        <input type="email" autoComplete="username" value={me.email} readOnly hidden />
        <div className="pair">
          <Password label="Current password" autoComplete="current-password" {...field("current")} />
          <Password label="New password" autoComplete="new-password" minLength={10} placeholder="At least 10 characters" {...field("password")} />
          <Password label="Confirm new password" autoComplete="new-password" minLength={10} {...field("confirm")} />
        </div>
        <button className="btn btn-cs justify-self-end" disabled={busy}>Change password</button>
      </form>
    </section>
  );
}

export default function Settings() {
  const { me } = useAdmin();
  const { confirm } = useFeedback();
  const { hash } = useLocation();
  const state = useLoad(load);
  const { busy, run } = useAction();
  const ready = state.data !== null;
  useEffect(() => { if (hash === "#account" && ready) document.getElementById("account")?.scrollIntoView(); }, [hash, ready]);

  const pause = async (ai_paused) => {
    if (ai_paused && !await confirm("Pause AI for all students? Chat, exams, mind maps and everything else that uses AI stops until you turn it back on.", "Pause AI")) return;
    const saved = await run("/limits", { method: "PUT", body: { ai_paused } }, ai_paused ? "AI is paused." : "AI is back on.");
    if (saved) state.setData(saved);
  };

  return (
    <>
      <PageHead title="Settings" text="Limits for all students, spending caps and your own account." />
      <Loaded state={state} label="Loading settings">
        {(data) => (
          <div className="stack" style={{ gap: "1.25rem" }}>
            <section className="panel option-line">
              <div><h2 className="panel-title">Maintenance mode</h2><p className="small muted">Pauses every AI feature. Students can still sign in and read their saved work.</p></div>
              <Switch label="Maintenance mode" checked={data.values.ai_paused} disabled={!me.can.limits || busy} onChange={pause} />
            </section>
            <Limits data={data} onSaved={state.setData} />
            <Account />
          </div>
        )}
      </Loaded>
    </>
  );
}
