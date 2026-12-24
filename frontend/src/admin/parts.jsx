import { useState } from "react";
import { Modal } from "react-bootstrap";
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { CircleAlert, CircleCheck, CircleDashed, CircleOff, Eye, EyeOff, KeyRound, TriangleAlert } from "lucide-react";
import IconButton from "../components/IconButton";
import { count, day, short, usd } from "./format";

export function PageHead({ title, text, children }) {
  return (
    <header className="page-head">
      <div><h1>{title}</h1><p>{text}</p></div>
      {children && <div className="page-actions">{children}</div>}
    </header>
  );
}

export function Stat({ icon: Icon, label, value, note, tone = "" }) {
  return (
    <div className="stat">
      <span className="label"><Icon size={16} />{label}</span>
      <span className="value num">{value}</span>
      {note && <span className={`small ${tone || "muted"}`}>{note}</span>}
    </div>
  );
}

const HEALTH = {
  ok: ["good", CircleCheck], unused: ["", CircleDashed], off: ["", CircleOff], no_key: ["", KeyRound],
  limited: ["gold", TriangleAlert], failing: ["gold", TriangleAlert], rejected: ["bad", CircleAlert],
};

export function Health({ health }) {
  const [tone, Icon] = HEALTH[health.state] ?? HEALTH.unused;
  return <span className={`chip ${tone}`} title={health.detail || undefined}><Icon size={14} />{health.text}</span>;
}

export function Warnings({ items }) {
  if (!items.length) return <p className="note good"><CircleCheck size={19} />Nothing needs your attention.</p>;
  return (
    <ul className="stack admin-warnings">
      {items.map((item) => (
        <li key={item.title} className={`note ${item.level === "bad" ? "bad" : ""}`}>
          {item.level === "bad" ? <CircleAlert size={19} /> : <TriangleAlert size={19} />}
          <span className="break"><strong>{item.title}</strong><br />{item.text}</span>
        </li>
      ))}
    </ul>
  );
}

export function Switch({ checked, onChange, label, disabled }) {
  return (
    <span className="switch">
      <input type="checkbox" role="switch" aria-label={label} title={label} checked={checked} disabled={disabled}
        onChange={(e) => onChange(e.target.checked)} />
      <span />
    </span>
  );
}

export function Password({ label, value, onChange, visible: always = false, ...props }) {
  const [visible, setVisible] = useState(always);
  return (
    <label className="field"><span>{label}</span>
      <span className="password">
        <input className="form-control" type={visible ? "text" : "password"} value={value} onChange={(e) => onChange(e.target.value)} required {...props} />
        <IconButton label={visible ? "Hide" : "Show"} onClick={() => setVisible((v) => !v)}>{visible ? <EyeOff size={18} /> : <Eye size={18} />}</IconButton>
      </span>
    </label>
  );
}

/** A table that scrolls sideways inside its own panel when there is no room. */
export function Table({ head, children, label }) {
  return (
    <div className="panel admin-table" tabIndex={0} role="region" aria-label={label}>
      <table>
        <thead><tr>{head.map((text, i) => <th key={i} scope="col">{text || <span className="visually-hidden">Actions</span>}</th>)}</tr></thead>
        <tbody>{children}</tbody>
      </table>
    </div>
  );
}

export function FormModal({ title, action, busy, onClose, onSubmit, size, children }) {
  return (
    <Modal show onHide={onClose} centered size={size} aria-labelledby="admin-modal-title">
      <form onSubmit={(e) => { e.preventDefault(); onSubmit(); }}>
        <Modal.Header closeButton><Modal.Title id="admin-modal-title">{title}</Modal.Title></Modal.Header>
        <Modal.Body><div className="stack">{children}</div></Modal.Body>
        <Modal.Footer>
          <button type="button" className="btn btn-ghost" onClick={onClose}>Cancel</button>
          <button className="btn btn-cs" disabled={busy}>{busy ? "Saving…" : action}</button>
        </Modal.Footer>
      </form>
    </Modal>
  );
}

export const Pager = ({ page, size, total, onPage }) => total > size && (
  <nav className="row-flex between wrap" aria-label="Pages">
    <span className="small muted">{(page - 1) * size + 1} to {Math.min(page * size, total)} of {count(total)}</span>
    <span className="row-flex">
      <button type="button" className="btn btn-ghost btn-sm" disabled={page === 1} onClick={() => onPage(page - 1)}>Previous</button>
      <button type="button" className="btn btn-ghost btn-sm" disabled={page * size >= total} onClick={() => onPage(page + 1)}>Next</button>
    </span>
  </nav>
);

export function Segmented({ label, value, options, onChange }) {
  return (
    <div className="segmented" role="group" aria-label={label}>
      {options.map(([key, text]) => (
        <button key={key} type="button" className={value === key ? "active" : ""} aria-pressed={value === key} onClick={() => onChange(key)}>{text}</button>
      ))}
    </div>
  );
}

const MEASURES = {
  requests: { label: "Requests", bars: [["answered", "Answered", "var(--chart)"], ["failed", "Failed", "var(--chart-bad)"]], show: count },
  tokens: { label: "Tokens", bars: [["tokens", "Tokens", "var(--chart)"]], show: short },
  cost: { label: "Cost", bars: [["cost", "Estimated cost", "var(--chart)"]], show: usd },
};

function Tip({ active, payload, measure }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  const { bars, show } = MEASURES[measure];
  return (
    <div className="chart-tip">
      <strong>{day(row.day)}</strong>
      {bars.map(([key, label]) => <span key={key}>{label}: {show(row[key])}</span>)}
      {measure === "tokens" && <span className="muted">{short(row.input_tokens)} in, {short(row.output_tokens)} out</span>}
    </div>
  );
}

/** AI use by day. One measure at a time, so there is only ever one scale. */
export function UsageChart({ days, height = 240, table = false }) {
  const [measure, setMeasure] = useState("requests");
  const rows = days.map((d) => ({ ...d, cost: Number(d.cost), answered: d.requests - d.failed, tokens: d.input_tokens + d.output_tokens }));
  const { bars, show } = MEASURES[measure];
  const empty = rows.every((row) => bars.every(([key]) => !row[key]));
  return (
    <div className="stack">
      <div className="row-flex between wrap">
        <Segmented label="Measure" value={measure} onChange={setMeasure} options={Object.entries(MEASURES).map(([key, m]) => [key, m.label])} />
        {bars.length > 1 && (
          <span className="row-flex small muted">{bars.map(([key, label, color]) => <span key={key} className="chart-key"><i style={{ background: color }} />{label}</span>)}</span>
        )}
      </div>
      {empty ? <p className="muted admin-quiet" style={{ height }}>Nothing recorded for these days yet.</p> : (
        <div role="img" aria-label={`${MEASURES[measure].label} by day, last ${rows.length} days`}>
          <ResponsiveContainer width="100%" height={height}>
            <BarChart data={rows} margin={{ top: 8, right: 4, left: -6, bottom: 0 }} barCategoryGap="22%">
              <CartesianGrid stroke="var(--line-soft)" vertical={false} />
              <XAxis dataKey="day" tickFormatter={day} stroke="var(--muted)" tick={{ fontSize: 12 }} tickLine={false} axisLine={false} minTickGap={28} />
              <YAxis tickFormatter={measure === "cost" ? show : short} allowDecimals={measure === "cost"} stroke="var(--muted)" tick={{ fontSize: 12 }} tickLine={false} axisLine={false} width={56} />
              <Tooltip content={<Tip measure={measure} />} cursor={{ fill: "var(--line-soft)" }} />
              {bars.map(([key, label, color]) => (
                <Bar key={key} dataKey={key} name={label} stackId="day" fill={color} stroke="var(--surface-3)" strokeWidth={bars.length > 1 ? 1 : 0}
                  radius={3} maxBarSize={34} isAnimationActive={false} />
              ))}
            </BarChart>
          </ResponsiveContainer>
        </div>
      )}
      {table && (
        <details className="admin-details">
          <summary>Show the numbers</summary>
          <Table label="AI use by day" head={["Day", "Requests", "Failed", "Tokens in", "Tokens out", "Cost"]}>
            {rows.toReversed().map((r) => (
              <tr key={r.day}><td>{day(r.day)}</td><td>{count(r.requests)}</td><td>{count(r.failed)}</td><td>{count(r.input_tokens)}</td><td>{count(r.output_tokens)}</td><td>{usd(r.cost)}</td></tr>
            ))}
          </Table>
        </details>
      )}
    </div>
  );
}
