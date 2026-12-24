import { Link } from "react-router-dom";
import { Activity, Boxes, Coins, Cpu, GraduationCap, Users, Waypoints } from "lucide-react";
import Loaded from "../../components/Loaded";
import { useLoad } from "../../lib/useLoad";
import { ago, count, ms, short, usd } from "../format";
import { Health, PageHead, Stat, UsageChart, Warnings } from "../parts";
import { adminApi, useRefresh } from "../session";

const load = () => adminApi("/overview");

export default function Overview() {
  const state = useLoad(load);
  useRefresh(state.reload);
  return (
    <>
      <PageHead title="Overview" text="Students, AI use and provider health. Days are counted in UTC.">
        <Link to="/admin/providers" className="btn btn-ghost"><Boxes size={17} />Manage providers</Link>
        <Link to="/admin/models" className="btn btn-cs"><Waypoints size={17} />Configure routing</Link>
      </PageHead>
      <Loaded state={state} label="Loading the overview">
        {({ students, now, days, providers, warnings, activity, monthly_spend_cap: cap }) => {
          const on = providers.filter((p) => p.health.state !== "off");
          const month = days.reduce((sum, d) => ({ requests: sum.requests + d.requests, failed: sum.failed + d.failed }), { requests: 0, failed: 0 });
          return (
            <div className="stack" style={{ gap: "1.25rem" }}>
              <div className="stat-grid">
                <Stat icon={GraduationCap} label="Total students" value={count(students.total)} note={`${count(students.new_this_month)} new this month`} />
                <Stat icon={Users} label="Active students" value={count(students.active)} note="In the last 7 days" />
                <Stat icon={Activity} label="AI requests" value={count(month.requests)}
                  note={month.requests ? `30 days, ${Math.round((1 - month.failed / month.requests) * 100)}% answered` : "In the last 30 days"} />
                <Stat icon={Cpu} label="Tokens this month" value={short(now.month_tokens)} note={`${short(now.day_tokens)} today`} />
                <Stat icon={Coins} label="Estimated cost" value={usd(now.month_cost)}
                  note={now.month_forecast != null ? `About ${usd(now.month_forecast)} by month end` : cap != null ? `This month, cap ${usd(cap)}` : "This month so far"} />
                <Stat icon={Boxes} label="Providers working" value={`${on.filter((p) => ["ok", "unused"].includes(p.health.state)).length} of ${on.length}`}
                  note={`${count(now.minute_requests)} requests in the last minute`} />
              </div>
              <div className="admin-split">
                <section className="panel">
                  <div className="panel-head"><h2 className="panel-title">AI use, last 30 days</h2><Link to="/admin/usage" className="text-link small">See details</Link></div>
                  <UsageChart days={days} />
                </section>
                <section className="panel">
                  <div className="panel-head"><h2 className="panel-title">Provider health</h2><Link to="/admin/providers" className="text-link small">View all</Link></div>
                  <ul className="rows">
                    {providers.map((p) => (
                      <li key={p.id} className="between wrap">
                        <span><strong>{p.name}</strong><br /><span className="small muted">{count(p.today.requests)} requests today, {ms(p.latency_ms)}</span></span>
                        <Health health={p.health} />
                      </li>
                    ))}
                  </ul>
                </section>
              </div>
              <div className="admin-halves">
                <section className="panel">
                  <div className="panel-head"><h2 className="panel-title">Usage warnings</h2><Link to="/admin/settings" className="text-link small">Adjust limits</Link></div>
                  <Warnings items={warnings} />
                </section>
                <section className="panel">
                  <div className="panel-head"><h2 className="panel-title">Recent admin activity</h2><Link to="/admin/activity" className="text-link small">Full log</Link></div>
                  <ul className="rows">
                    {activity.map((item) => (
                      <li key={item.id} className="between">
                        <span className="break">{item.action}{item.target && <>: <strong>{item.target}</strong></>}<br /><span className="small muted">{item.actor_name}</span></span>
                        <span className="small muted nowrap">{ago(item.created_at)}</span>
                      </li>
                    ))}
                  </ul>
                </section>
              </div>
            </div>
          );
        }}
      </Loaded>
    </>
  );
}
