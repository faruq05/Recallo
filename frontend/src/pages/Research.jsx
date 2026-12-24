import { useCallback, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { FolderSearch, Microscope, Pencil, Plus, Trash2 } from "lucide-react";
import ContainerModal from "../components/ContainerModal";
import EmptyState from "../components/EmptyState";
import IconButton from "../components/IconButton";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useLoad } from "../lib/useLoad";
import { count, day, ICONS } from "../lib/research";
import { useFeedback } from "../context/FeedbackContext";
import "../styles/research.css";

const load = () => api("/research/containers");

export default function Research() {
  const { data, error, reload } = useLoad(load);
  const { notify, confirm } = useFeedback();
  const navigate = useNavigate();
  const [editing, setEditing] = useState(null);

  const remove = useCallback(async (item) => {
    if (!(await confirm(`Delete "${item.name}" with all its papers, reports and saved topics?`))) return;
    try {
      await api(`/research/containers/${item.id}`, { method: "DELETE" });
      await reload();
    } catch (problem) {
      notify(problem.message, "danger");
    }
  }, [confirm, notify, reload]);

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Research Workspace</h1>
          <p>Organize research papers, analyze literature, discover research gaps, and develop research methodologies with AI.</p>
        </div>
        <button type="button" className="btn btn-cs" onClick={() => setEditing({})}>
          <Plus size={18} /> Create Research Container
        </button>
      </header>

      {error ? (
        <EmptyState icon={FolderSearch} title="Could not load your research" text={error.message}>
          <button type="button" className="btn btn-cs" onClick={reload}>Try again</button>
        </EmptyState>
      ) : data === null ? <Spinner label="Loading your research" /> : data.length === 0 ? (
        <EmptyState icon={Microscope} title="Start your first research container"
          text="A container keeps the papers and reports of one project together, apart from everything else.">
          <button type="button" className="btn btn-cs" onClick={() => setEditing({})}>Create Research Container</button>
        </EmptyState>
      ) : (
        <div className="card-grid research-grid">
          {data.map((item, index) => {
            const Icon = ICONS[item.icon] || ICONS.flask;
            return (
              <article key={item.id} className="panel container-card lift rise" style={{ "--i": Math.min(index, 8) }}>
                <div className="row-flex" style={{ alignItems: "flex-start" }}>
                  <span className="icon-tile"><Icon size={22} /></span>
                  <div className="push-text">
                    <h2 className="break">{item.name}</h2>
                    <p className="small accent break">{item.subject}</p>
                  </div>
                </div>
                <p className="muted clamp">{item.description}</p>
                <p className="small muted">
                  {count(item.paper_count, "paper")} · {count(item.report_count, "report")} · Updated {day(item.updated_at)}
                </p>
                <div className="container-actions">
                  <Link to={`/research/${item.id}`} className="btn btn-cs btn-sm">Open container</Link>
                  <IconButton label={`Edit ${item.name}`} onClick={() => setEditing(item)}><Pencil size={17} /></IconButton>
                  <IconButton className="danger" label={`Delete ${item.name}`} onClick={() => remove(item)}><Trash2 size={17} /></IconButton>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {editing && (
        <ContainerModal container={editing.id ? editing : null} onClose={() => setEditing(null)}
          onSaved={(saved) => {
            setEditing(null);
            if (editing.id) reload();
            else navigate(`/research/${saved.id}`);
          }} />
      )}
    </div>
  );
}
