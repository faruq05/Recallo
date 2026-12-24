import { useCallback, useState } from "react";
import { Link, useLocation, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, FolderSearch, Sparkles } from "lucide-react";
import EmptyState from "../components/EmptyState";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useLoad } from "../lib/useLoad";
import { count, featureOf, FOCUS_ONLY, MAX_SELECTED, OPTION_FIELDS } from "../lib/research";
import { useFeedback } from "../context/FeedbackContext";
import "../styles/research.css";

/** Choose the papers and options of one feature, then generate. */
export default function ResearchGenerate() {
  const { containerId, kind } = useParams();
  const load = useCallback(() => api(`/research/containers/${containerId}`), [containerId]);
  const { data, error } = useLoad(load);
  const { notify } = useFeedback();
  const navigate = useNavigate();
  const passed = useLocation().state?.papers;
  const [picked, setPicked] = useState(null);
  const [options, setOptions] = useState({});
  const [busy, setBusy] = useState(false);
  const feature = featureOf(kind);

  if (error || !feature) {
    return (
      <div className="page">
        <EmptyState icon={FolderSearch} title="Not found" text={error?.message || "There is no such research feature."}>
          <Link to="/research" className="btn btn-cs">Back to Research Workspace</Link>
        </EmptyState>
      </div>
    );
  }
  if (!data) return <Spinner />;

  // Start with what was selected in the library, or with everything.
  const initial = passed?.length ? passed : data.papers.map((p) => p.id).slice(0, MAX_SELECTED);
  const chosen = (picked ?? initial).filter((id) => data.papers.some((p) => p.id === id));
  const ready = chosen.length >= feature.min && chosen.length <= MAX_SELECTED;
  const toggle = (id) => setPicked(chosen.includes(id) ? chosen.filter((x) => x !== id) : [...chosen, id]);

  const generate = async (e) => {
    e.preventDefault();
    setBusy(true);
    try {
      const report = await api(`/research/containers/${containerId}/reports`,
        { method: "POST", body: { kind, paper_ids: chosen, options } });
      navigate(`/research/reports/${report.id}`, { replace: true });
    } catch (problem) {
      notify(problem.message, "danger");
      setBusy(false);
    }
  };

  return (
    <form className="page narrow" onSubmit={generate}>
      <Link to={`/research/${containerId}`} className="back-link"><ArrowLeft size={17} /> {data.container.name}</Link>
      <header className="page-head">
        <div>
          <div className="row-flex"><span className="icon-tile"><feature.icon size={22} /></span><h1>{feature.name}</h1></div>
          <p>{feature.text}</p>
        </div>
      </header>

      <fieldset className="panel stack">
        <legend>Papers</legend>
        <p className="small muted">Choose {feature.min > 1 ? `${feature.min} to ${MAX_SELECTED}` : `up to ${MAX_SELECTED}`} papers.</p>
        {data.papers.map((paper) => (
          <label key={paper.id} className="pick-row">
            <input type="checkbox" className="form-check-input" checked={chosen.includes(paper.id)} onChange={() => toggle(paper.id)} />
            <span className="paper-main">
              <span className="break">{paper.title}</span>
              <span className="small muted break">{paper.filename} · {count(paper.page_count, "page")}</span>
            </span>
          </label>
        ))}
        {data.papers.length === 0 && <p>This container has no papers yet.</p>}
      </fieldset>

      <fieldset className="panel stack">
        <legend>Options <span className="small muted">(optional)</span></legend>
        {(OPTION_FIELDS[kind] || FOCUS_ONLY).map((field) => (
          <label key={field.key} className="field">
            <span>{field.label}</span>
            {field.choices ? (
              <select className="form-select" value={options[field.key] || ""} onChange={(e) => setOptions({ ...options, [field.key]: e.target.value })}>
                <option value="">Any</option>
                {field.choices.map((c) => <option key={c}>{c}</option>)}
              </select>
            ) : (
              <input className="form-control" maxLength={500} placeholder={field.placeholder} value={options[field.key] || ""}
                onChange={(e) => setOptions({ ...options, [field.key]: e.target.value })} />
            )}
          </label>
        ))}
      </fieldset>

      <p className="small muted">
        The free AI service reads a few pages at a time, so papers it has not read yet can take a minute or more each.
      </p>
      <button type="submit" className="btn btn-cs btn-lg" disabled={!ready || busy}>
        <Sparkles size={18} /> Generate Report
      </button>
    </form>
  );
}
