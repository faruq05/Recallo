import { useCallback, useState } from "react";
import { Link } from "react-router-dom";
import { Activity, CalendarDays, Clock, Coins, Cpu, OctagonAlert } from "lucide-react";
import Loaded from "../../components/Loaded";
import { Meter } from "../../components/Meter";
import { useLoad } from "../../lib/useLoad";
import { ago, count, ms, short, usd } from "../format";
import { Health, PageHead, Segmented, Stat, Table, UsageChart, Warnings } from "../parts";
import { adminApi, useRefresh } from "../session";

const RANGES = [[7, "7 days"], [30, "30 days"], [90, "90 days"]];
const WHY = { limited: "Limit reached", rejected: "Key rejected", error: "Failed" };

function Share({ used, limit, label, unit }) {
  const percent = Math.min(100, (used / limit) * 100);
  return (
    <div className="usage-bar">
      <span className="row-flex between small"><span>{label}</span><span className="muted">{count(used)} of {count(limit)} {unit}</span></span>
      <Meter value={percent} label={label} tone={percent >= 100 ? "bad" : ""} />
    </div>
  );
}

const Rows = ({ rows, cells }) => rows.map((row, i) => (
  <tr key={i}>{cells(row)}<td>{count(row.requests)}</td><td>{count(row.failed)}</td><td>{short(row.input_tokens)}</td><td>{short(row.output_tokens)}</td><td>{ms(row.latency_ms)}</td><td>{usd(row.cost)}</td></tr>
));
const NUMBERS = ["Requests", "Failed", "Tokens in", "Tokens out", "Avg. time", "Est. cost"];

export default function Usage() {
  const [days, setDays] = useState(30);
  const state = useLoad(useCallback(() => adminApi(`/usage?days=${days}`), [days]));
  useRefresh(state.reload);
  return (
    <>
      <PageHead title="Usage & Limits" text="Every request sent to an AI provider, with what it used and cost. Days are counted in UTC.">
        <Segmented label="Period" value={days} options={RANGES} onChange={setDays} />
        <Link to="/admin/settings" className="btn btn-ghost">Change limits</Link>
      </PageHead>
      <Loaded state={state} label="Loading usage">
        {(data) => {
          const { now, totals, limits: { values, defaults } } = data;
          const daily = values.total_daily ?? defaults.total_daily;
          return (
            <div className="stack" style={{ gap: "1.25rem" }}>
              {data.warnings.length > 0 && <Warnings items={data.warnings} />}
              <div className="stat-grid">
                <Stat icon={Clock} label="Last minute" value={count(now.minute_requests)} note="requests" />
                <Stat icon={Activity} label="Today" value={count(now.day_requests)} note={`${short(now.day_tokens)} tokens`} />
                <Stat icon={CalendarDays} label="This month" value={count(now.month_requests)} note={`${short(now.month_tokens)} tokens`} />
                <Stat icon={Cpu} label="Tokens" value={short(totals.input_tokens + totals.output_tokens)} note={`${short(totals.input_tokens)} in, ${short(totals.output_tokens)} out`} />
                <Stat icon={Coins} label="Estimated cost" value={usd(now.month_cost)} note={`${usd(now.day_cost)} today`} />
                <Stat icon={OctagonAlert} label="Failed requests" value={count(totals.failed)} note={totals.requests ? `${(totals.failed / totals.requests * 100).toFixed(1)}% of ${count(totals.requests)}` : `Last ${days} days`} />
              </div>
              <section className="panel">
                <div className="panel-head"><h2 className="panel-title">History</h2></div>
                <UsageChart days={data.days} table />
              </section>
              <div className="admin-halves">
                <section className="panel stack">
                  <h2 className="panel-title">Limits set by you</h2>
                  <Share label="AI actions by everyone today" used={data.actions_today} limit={daily || 1} unit="actions" />
                  {[["Spent today", now.day_cost, values.daily_spend_cap], ["Spent this month", now.month_cost, values.monthly_spend_cap]].map(([label, used, cap]) => cap != null && (
                    <div key={label} className="usage-bar">
                      <span className="row-flex between small"><span>{label}</span><span className="muted">{usd(used)} of {usd(cap)}</span></span>
                      <Meter value={cap ? Math.min(100, used / cap * 100) : 100} label={label} tone={used >= cap ? "bad" : ""} />
                    </div>
                  ))}
                  {data.providers.flatMap((p) => [
                    p.requests_per_minute && <Share key={`${p.id}m`} label={`${p.name}, last minute`} used={p.minute_requests} limit={p.requests_per_minute} unit="requests" />,
                    p.requests_per_day && <Share key={`${p.id}d`} label={`${p.name}, today`} used={p.today.requests} limit={p.requests_per_day} unit="requests" />,
                    p.tokens_per_day && <Share key={`${p.id}t`} label={`${p.name}, today`} used={p.today.tokens} limit={p.tokens_per_day} unit="tokens" />,
                  ])}
                  <p className="small muted">An action is one thing a student does, such as a chat message or an exam. It can take more than one request.</p>
                </section>
                <section className="panel stack">
                  <h2 className="panel-title">Limits reported by providers</h2>
                  {data.providers.map((p) => (
                    <div key={p.id} className="stack" style={{ gap: ".6rem" }}>
                      <span className="row-flex between wrap"><strong>{p.name}</strong><Health health={p.health} /></span>
                      {p.models.map((m) => m.quota.limit_requests && (
                        <Share key={m.name} label={<><span className="mono">{m.name}</span> <span className="muted">{ago(m.quota.seen_at).toLowerCase()}</span></>}
                          used={m.quota.limit_requests - m.quota.remaining_requests} limit={m.quota.limit_requests} unit="requests" />
                      ))}
                      {!p.models.length && <p className="small muted">This provider has not reported a remaining quota.</p>}
                    </div>
                  ))}
                </section>
              </div>
              <Table label="Use by model" head={["Model", "Provider", ...NUMBERS]}>
                {data.by_model.length ? <Rows rows={data.by_model} cells={(r) => <><td className="mono">{r.model}</td><td className="nowrap">{r.provider}</td></>} />
                  : <tr><td colSpan={8} className="muted">No requests in this period.</td></tr>}
              </Table>
              {data.by_feature.length > 0 && <Table label="Use by feature" head={["Feature", ...NUMBERS]}><Rows rows={data.by_feature} cells={(r) => <td>{r.feature}</td>} /></Table>}
              <section>
                <div className="group-head mt-2"><h2><OctagonAlert size={19} />Latest failed requests</h2></div>
                {data.errors.length ? (
                  <Table label="Failed requests" head={["When", "Provider", "Model", "Feature", "Problem"]}>
                    {data.errors.map((e, i) => (
                      <tr key={i}><td className="nowrap muted">{ago(e.created_at)}</td><td className="nowrap">{e.provider}</td><td className="mono">{e.model}</td><td>{e.feature}</td>
                        <td className="break"><span className={`chip ${e.status === "rejected" ? "bad" : "gold"}`}>{WHY[e.status]}{e.http_status ? ` ${e.http_status}` : ""}</span> <span className="small muted">{e.error}</span></td></tr>
                    ))}
                  </Table>
                ) : <p className="muted">Nothing has failed.</p>}
              </section>
            </div>
          );
        }}
      </Loaded>
    </>
  );
}
