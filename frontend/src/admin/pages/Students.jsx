import { useCallback, useEffect, useState } from "react";
import { Modal } from "react-bootstrap";
import { Ban, Crown, GraduationCap, Search, Users } from "lucide-react";
import Loaded from "../../components/Loaded";
import Spinner from "../../components/Spinner";
import { useFeedback } from "../../context/FeedbackContext";
import { useLoad } from "../../lib/useLoad";
import { ago, count, date, short, toNumber, usd } from "../format";
import { PageHead, Pager, Segmented, Stat, Table, UsageChart } from "../parts";
import { adminApi, useAction, useAdmin, useSettled } from "../session";

const FILTERS = [["", "All"], ["free", "Free"], ["premium", "Premium"], ["suspended", "Suspended"]];
const Status = ({ student }) => student.suspended ? <span className="chip bad">Suspended</span>
  : student.used_today >= student.allowed_today ? <span className="chip gold">Limit reached</span> : <span className="chip good">Active</span>;
const plan = (limits) => `${count(limits.daily)} actions a day${limits.monthly != null ? `, ${count(limits.monthly)} a month` : ""}`;

function Student({ id, onClose, onChanged }) {
  const { me } = useAdmin();
  const { confirm, notify } = useFeedback();
  const state = useLoad(useCallback(() => adminApi(`/students/${id}`), [id]));
  const { busy, run } = useAction();
  const [form, setForm] = useState(null);
  const student = state.data;
  const can = me.can.students;

  useEffect(() => {
    if (student) setForm({ plan: student.plan, daily_limit: student.daily_limit ?? "", monthly_limit: student.monthly_limit ?? "", disabled_features: student.disabled_features });
  }, [student]);
  useEffect(() => { if (state.error) { notify(state.error.message, "danger"); onClose(); } }, [state.error, notify, onClose]);

  const send = async (body, done) => {
    const saved = await run(`/students/${id}`, { method: "PUT", body }, done);
    if (saved) { state.setData(saved); onChanged(); }
  };
  const save = (e) => {
    e.preventDefault();
    send({ ...form, daily_limit: toNumber(form.daily_limit), monthly_limit: toNumber(form.monthly_limit) }, "Saved.");
  };
  const suspend = async () => {
    if (student.suspended) return send({ suspended: false }, "Account reactivated.");
    if (await confirm(`Suspend ${student.email}? They are signed out and cannot sign in until you reactivate them. Nothing is deleted.`, "Suspend")) send({ suspended: true }, "Account suspended.");
  };

  return (
    <Modal show onHide={onClose} centered size="lg" scrollable aria-label="Student">
      <Modal.Header closeButton><Modal.Title className="break">{student ? student.name || student.email : "Student"}</Modal.Title></Modal.Header>
      <Modal.Body>
        {!student || !form ? <Spinner /> : (
          <div className="stack" style={{ gap: "1.25rem" }}>
            <div className="row-flex wrap"><Status student={student} /><span className="muted break">{student.email}</span></div>
            <dl className="facts">
              <div><dt>Registered</dt><dd>{date(student.created_at)}</dd></div>
              <div><dt>Last sign-in</dt><dd>{ago(student.last_sign_in_at)}</dd></div>
              <div><dt>Actions today</dt><dd>{count(student.used_today)} of {count(student.allowed_today)}</dd></div>
              <div><dt>Actions this month</dt><dd>{count(student.used_month)}{student.allowed_month != null && ` of ${count(student.allowed_month)}`}</dd></div>
              <div><dt>Tokens, 30 days</dt><dd>{short(student.tokens)}</dd></div>
              <div><dt>Estimated cost, 30 days</dt><dd>{usd(student.cost)}</dd></div>
            </dl>
            <UsageChart days={student.days} height={170} />
            {student.by_feature.length > 0 && <p className="small muted">Most used: {student.by_feature.slice(0, 4).map((f) => `${f.label} (${count(f.requests)})`).join(", ")}</p>}
            <form className="stack" onSubmit={save}>
              <fieldset disabled={!can || busy} className="stack">
                <div className="field"><span id="plan-label">Plan</span>
                  <span><Segmented label="Plan" value={form.plan} options={[["free", "Free"], ["premium", "Premium"]]} onChange={(value) => setForm((f) => ({ ...f, plan: value }))} /></span></div>
                <div className="pair">
                  {[["daily_limit", "Own daily limit"], ["monthly_limit", "Own monthly limit"]].map(([key, label]) => (
                    <label key={key} className="field"><span>{label}</span>
                      <input className="form-control" type="number" min={0} step={1} placeholder="Same as the plan" value={form[key]} onChange={(e) => setForm((f) => ({ ...f, [key]: e.target.value }))} /></label>
                  ))}
                </div>
                <div className="field"><span>Features</span>
                  <div className="checks">
                    {student.all_features.map(({ key, label }) => (
                      <label key={key} className="check"><input type="checkbox" checked={!form.disabled_features.includes(key)}
                        onChange={(e) => setForm((f) => ({ ...f, disabled_features: e.target.checked ? f.disabled_features.filter((k) => k !== key) : [...f.disabled_features, key] }))} />{label}</label>
                    ))}
                  </div>
                  <span className="small muted">Turning one off stops new AI work. What the student already saved stays readable.</span></div>
              </fieldset>
              {can && (
                <div className="row-flex between wrap">
                  <button type="button" className={`btn ${student.suspended ? "btn-ghost" : "btn-danger"}`} disabled={busy} onClick={suspend}>{student.suspended ? "Reactivate account" : <><Ban size={17} />Suspend account</>}</button>
                  <button className="btn btn-cs" disabled={busy}>{busy ? "Saving…" : "Save changes"}</button>
                </div>
              )}
            </form>
          </div>
        )}
      </Modal.Body>
    </Modal>
  );
}

export default function Students() {
  const [text, setText] = useState("");
  const [filter, setFilter] = useState("");
  const [sort, setSort] = useState("newest");
  const [page, setPage] = useState(1);
  const [open, setOpen] = useState(null);
  const search = useSettled(text.trim());
  const state = useLoad(useCallback(() => adminApi(`/students?${new URLSearchParams({ search, filter, sort, page })}`), [search, filter, sort, page]));
  const close = useCallback(() => setOpen(null), []);
  const pick = (set) => (value) => { set(value); setPage(1); };

  return (
    <>
      <PageHead title="Students" text="What each student uses, their plan and limits, and access to their account." />
      <div className="stack">
        <div className="row-flex wrap" style={{ gap: ".75rem" }}>
          <label className="search"><Search size={17} /><span className="visually-hidden">Search students</span>
            <input className="form-control" type="search" placeholder="Name or email" value={text} onChange={(e) => pick(setText)(e.target.value)} /></label>
          <Segmented label="Show" value={filter} options={FILTERS} onChange={pick(setFilter)} />
          <select className="form-select push" style={{ width: "auto" }} aria-label="Sort by" value={sort} onChange={(e) => pick(setSort)(e.target.value)}>
            <option value="newest">Newest first</option><option value="usage">Most AI use first</option>
          </select>
        </div>
        <Loaded state={state} label="Loading students">
          {({ students, total, size, counts, plans }) => (
            <div className="stack">
              <div className="stat-grid">
                <Stat icon={GraduationCap} label="Free plan" value={count(counts.total - counts.premium)} note={plan(plans.free)} />
                <Stat icon={Crown} label="Premium plan" value={count(counts.premium)} note={plan(plans.premium)} />
                <Stat icon={Users} label="Active" value={count(counts.active)} note="In the last 7 days" />
                <Stat icon={Ban} label="Suspended" value={count(counts.suspended)} note={`${count(counts.total)} students in total`} />
              </div>
              <Table label="Students" head={["Student", "Plan", "Registered", "Today", "This month", "Tokens, 30 days", "Status", ""]}>
                {students.length ? students.map((s) => (
                  <tr key={s.user_id}>
                    <td className="break"><strong>{s.name || s.email?.split("@")[0]}</strong><br /><span className="small muted">{s.email}</span></td>
                    <td><span className={`chip ${s.plan === "premium" ? "gold" : ""}`}>{s.plan === "premium" ? "Premium" : "Free"}</span></td>
                    <td className="nowrap muted">{date(s.created_at)}</td>
                    <td className="nowrap">{count(s.used_today)} / {count(s.allowed_today)}</td>
                    <td className="nowrap">{count(s.used_month)}{s.allowed_month != null && ` / ${count(s.allowed_month)}`}</td>
                    <td>{short(s.tokens)}</td>
                    <td><Status student={s} /></td>
                    <td><div className="actions"><button type="button" className="btn btn-ghost btn-sm" aria-label={`Manage ${s.email}`} onClick={() => setOpen(s.user_id)}>Manage</button></div></td>
                  </tr>
                )) : <tr><td colSpan={8} className="muted">{search || filter ? "No student matches." : "No students yet."}</td></tr>}
              </Table>
              <Pager page={page} size={size} total={total} onPage={setPage} />
            </div>
          )}
        </Loaded>
      </div>
      {open && <Student id={open} onClose={close} onChanged={state.reload} />}
    </>
  );
}
