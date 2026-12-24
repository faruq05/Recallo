import { useCallback, useState } from "react";
import { Search } from "lucide-react";
import Loaded from "../../components/Loaded";
import { useLoad } from "../../lib/useLoad";
import { moment } from "../format";
import { PageHead, Pager, Table } from "../parts";
import { adminApi, useSettled } from "../session";

const AREAS = { providers: "Providers", keys: "API keys", models: "Models and routing", limits: "Limits and settings", students: "Students", members: "Admin members" };

export default function Activity() {
  const [text, setText] = useState("");
  const [area, setArea] = useState("");
  const [page, setPage] = useState(1);
  const search = useSettled(text.trim());
  const state = useLoad(useCallback(() => adminApi(`/activity?${new URLSearchParams({ search, area, page })}`), [search, area, page]));
  return (
    <>
      <PageHead title="Activity Log" text="Every change made in this panel. Entries cannot be edited or deleted." />
      <div className="stack">
        <div className="row-flex wrap" style={{ gap: ".75rem" }}>
          <label className="search"><Search size={17} /><span className="visually-hidden">Search the log</span>
            <input className="form-control" type="search" placeholder="Admin, action or target" value={text} onChange={(e) => { setText(e.target.value); setPage(1); }} /></label>
          <select className="form-select" style={{ width: "auto" }} aria-label="Area" value={area} onChange={(e) => { setArea(e.target.value); setPage(1); }}>
            <option value="">All areas</option>{Object.entries(AREAS).map(([key, label]) => <option key={key} value={key}>{label}</option>)}
          </select>
        </div>
        <Loaded state={state} label="Loading the log">
          {({ items, total }) => (
            <div className="stack">
              <Table label="Activity" head={["Administrator", "What they did", "To", "When", "Result"]}>
                {items.length ? items.map((item) => (
                  <tr key={item.id}>
                    <td className="break"><strong>{item.actor_name}</strong><br /><span className="small muted">{item.actor_email}</span></td>
                    <td>{item.action}<br /><span className="small muted">{AREAS[item.area]}</span></td>
                    <td className="break">{item.target || "–"}</td>
                    <td className="nowrap muted">{moment(item.created_at)}</td>
                    <td><span className={`chip ${item.ok ? "good" : "bad"}`}>{item.ok ? "Success" : "Failed"}</span></td>
                  </tr>
                )) : <tr><td colSpan={5} className="muted">Nothing matches.</td></tr>}
              </Table>
              <Pager page={page} size={30} total={total} onPage={setPage} />
            </div>
          )}
        </Loaded>
      </div>
    </>
  );
}
