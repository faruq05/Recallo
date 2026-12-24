import { useCallback, useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  ArrowLeft, ArrowRight, Bookmark, Check, Copy, FileDown, FolderSearch, Pencil, Printer, RefreshCw, Sheet, Sparkles, Trash2,
} from "lucide-react";
import EditableTitle from "../components/EditableTitle";
import EmptyState from "../components/EmptyState";
import ReportSection from "../components/ReportSection";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useLoad } from "../lib/useLoad";
import { asMarkdown, day, download, featureOf, openPaper, runStep } from "../lib/research";
import { useFeedback } from "../context/FeedbackContext";
import "../styles/research.css";

/** Drives an unfinished report step by step while this page is open. */
function Generating({ report, onUpdate, onCancel }) {
  const [problem, setProblem] = useState(null);
  const [wait, setWait] = useState(0);
  const [attempt, setAttempt] = useState(0);
  const { done, total, label } = report.progress;

  useEffect(() => {
    if (wait > 0) {
      const timer = setTimeout(() => setWait(wait - 1), 1000);
      return () => clearTimeout(timer);
    }
    if (problem) return undefined;
    let live = true;
    runStep(report.id).then(
      (next) => { if (live) onUpdate(next); },
      (error) => {
        if (!live) return;
        // The free AI limit is per minute, so waiting is enough. Long waits are left to the reader.
        if (error.retryAfter && error.retryAfter <= 180) {
          setWait(error.retryAfter);
          setAttempt((n) => n + 1);
        } else if (error.retryAfter) {
          setProblem(`The free AI limit is used up for now. Retry in about ${Math.ceil(error.retryAfter / 60)} minutes.`);
        } else setProblem(error.message);
      },
    );
    return () => { live = false; };
  }, [report.id, done, wait, problem, attempt, onUpdate]);

  const percent = total ? Math.round((done / total) * 100) : 0;
  return (
    <div className="panel generating" aria-live="polite">
      <span className="icon-tile big"><Sparkles size={32} /></span>
      <h2>{problem ? "Generation paused" : "Generating your report"}</h2>
      <p className="muted break">{problem || (wait ? `The free AI service asked for a short pause. Continuing in ${wait}s.` : label)}</p>
      <div className="meter" style={{ "--value": percent }} role="progressbar" aria-valuenow={percent} aria-valuemin={0} aria-valuemax={100}><span /></div>
      <p className="small muted">Step {Math.min(done + 1, total)} of {total}. Finished steps are kept, so you can leave and come back.</p>
      <div className="page-actions">
        {problem && <button type="button" className="btn btn-cs" onClick={() => setProblem(null)}>Retry</button>}
        <button type="button" className="btn btn-ghost" onClick={onCancel}>Cancel report</button>
      </div>
    </div>
  );
}

export default function ResearchReport() {
  const { reportId } = useParams();
  const load = useCallback(async () => {
    const report = await api(`/research/reports/${reportId}`);
    const { container } = await api(`/research/containers/${report.container_id}`);
    return { report, container };
  }, [reportId]);
  const { data, setData, error } = useLoad(load);
  const { notify, confirm } = useFeedback();
  const navigate = useNavigate();
  const [draft, setDraft] = useState(null);
  const [column, setColumn] = useState("");
  const [instruction, setInstruction] = useState({});
  const [busy, setBusy] = useState("");

  const onUpdate = useCallback((report) => setData((d) => ({ ...d, report })), [setData]);

  if (error) {
    return (
      <div className="page">
        <EmptyState icon={FolderSearch} title="Could not open this report" text={error.message}>
          <Link to="/research" className="btn btn-cs">Back to Research Workspace</Link>
        </EmptyState>
      </div>
    );
  }
  if (!data || data.report.id !== reportId) return <Spinner label="Opening the report" />;

  const { report, container } = data;
  const back = `/research/${report.container_id}`;
  const ready = report.status === "ready";
  const content = draft ?? report.content;
  const sections = content.sections || [];
  const feature = featureOf(report.kind);
  const hasTable = sections.some((s) => s.table);

  const attempt = async (name, work) => {
    setBusy(name);
    try {
      await work();
    } catch (problem) {
      notify(problem.message, "danger");
    } finally {
      setBusy("");
    }
  };

  const cite = (n, page) => {
    const source = report.sources.find((s) => s.n === n);
    if (source) openPaper(source.paper_id, page).catch((problem) => notify(problem.message, "danger"));
  };
  const save = () => attempt("save", async () => {
    onUpdate(await api(`/research/reports/${reportId}`, { method: "PUT", body: { content: draft } }));
    setDraft(null);
    notify("Report saved.");
  });
  const remove = async () => {
    if (!(await confirm(ready ? "Delete this report?" : "Cancel and delete this report?"))) return;
    attempt("delete", async () => {
      await api(`/research/reports/${reportId}`, { method: "DELETE" });
      navigate(back);
    });
  };
  const rename = (title) => attempt("save", async () => {
    onUpdate(await api(`/research/reports/${reportId}`, { method: "PUT", body: { title } }));
  });
  const regenerate = () => attempt("regenerate", async () => {
    const made = await api(`/research/reports/${reportId}/regenerate`, { method: "POST" });
    setDraft(null);
    navigate(`/research/reports/${made.id}`);
  });
  const addColumn = (e) => {
    e.preventDefault();
    attempt("column", async () => {
      onUpdate(await api(`/research/reports/${reportId}/columns`, { method: "POST", body: { name: column } }));
      setColumn("");
    });
  };
  const rewrite = (key) => attempt(key, async () => {
    onUpdate(await api(`/research/reports/${reportId}/sections/${key}`,
      { method: "POST", body: { instruction: instruction[key] || "" } }));
  });
  const saveTopic = (id) => attempt(id, async () => {
    await api(`/research/reports/${reportId}/topics/${id}`, { method: "POST" });
    notify("Topic saved in the container.");
  });
  const toFile = (kind) => attempt(kind, () => download(`/research/reports/${reportId}/export/${kind}`, `${report.title}.${kind}`));
  const copy = () => attempt("copy", async () => {
    await navigator.clipboard.writeText(asMarkdown(report));
    notify("Report copied.");
  });
  const jump = (id) => document.getElementById(`s-${id}`)?.scrollIntoView({ behavior: "smooth", block: "start" });
  const toc = [...sections.filter((s) => s.level === 2), ...(content.workflow?.length ? [{ id: "workflow", title: "Workflow" }] : []),
    { id: "sources", title: "Sources" }];

  return (
    <div className={`page report-page ${hasTable ? "wide" : ""}`}>
      <Link to={back} className="back-link no-print"><ArrowLeft size={17} /> Back to {container.name}</Link>
      <header className="report-head">
        <p className="small accent">{feature.name}</p>
        <EditableTitle as="h1" title={report.title} label="Report" onSave={rename} />
        <p className="muted small">
          {container.name} · {day(report.created_at)} · <span className={`chip ${ready ? "good" : "gold"}`}>{ready ? (draft ? "Editing" : "Saved") : "In progress"}</span>
        </p>
        <p className="small muted break">Papers: {report.sources.map((s) => `[P${s.n}] ${s.title}`).join("; ")}</p>
      </header>

      {!ready ? <Generating key={report.id} report={report} onUpdate={onUpdate} onCancel={remove} /> : (
        <>
          <div className="report-actions no-print">
            {draft ? (
              <>
                <button type="button" className="btn btn-cs btn-sm" disabled={busy === "save"} onClick={save}><Check size={16} /> Save report</button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setDraft(null)}>Discard changes</button>
              </>
            ) : (
              <>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => setDraft(structuredClone(report.content))}><Pencil size={15} /> Edit</button>
                <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy} onClick={regenerate}><RefreshCw size={15} /> Regenerate</button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={copy}><Copy size={15} /> Copy</button>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => window.print()} title="Choose “Save as PDF” in the print window"><Printer size={15} /> Export PDF</button>
                <button type="button" className="btn btn-ghost btn-sm" disabled={busy === "docx"} onClick={() => toFile("docx")}><FileDown size={15} /> Export DOCX</button>
                {report.kind === "matrix" && ["csv", "xlsx"].map((kind) => (
                  <button key={kind} type="button" className="btn btn-ghost btn-sm" disabled={busy === kind} onClick={() => toFile(kind)}>
                    <Sheet size={15} /> {kind === "csv" ? "CSV" : "Excel"}
                  </button>
                ))}
                <button type="button" className="btn btn-ghost btn-sm" onClick={remove}><Trash2 size={15} /> Delete</button>
              </>
            )}
          </div>

          <div className="report-body">
            <nav className="report-toc no-print" aria-label="Table of contents">
              <details open={window.innerWidth >= 1100}>
                <summary>Contents</summary>
                <ol>{toc.map((s) => <li key={s.id}><button type="button" className="link-btn" onClick={() => jump(s.id)}>{s.title}</button></li>)}</ol>
              </details>
            </nav>
            <article className="report-doc panel">
              {report.sources.some((s) => s.partial) && (
                <p className="note">Some long papers were only read in part, so findings from their other pages may be missing.</p>
              )}
              {sections.map((item) => (
                <ReportSection key={item.id} item={item} editing={!!draft} onCite={cite}
                  onChange={(next) => setDraft((d) => ({ ...d, sections: d.sections.map((s) => (s.id === next.id ? next : s)) }))}>
                  {!draft && item.key && (
                    <div className="rewrite no-print">
                      <input className="form-control form-control-sm" maxLength={500} placeholder="What should change? (optional)"
                        aria-label={`Instruction for ${item.title}`} value={instruction[item.key] || ""}
                        onChange={(e) => setInstruction({ ...instruction, [item.key]: e.target.value })} />
                      <button type="button" className="btn btn-ghost btn-sm" disabled={!!busy} onClick={() => rewrite(item.key)}>
                        <RefreshCw size={14} /> {busy === item.key ? "Rewriting…" : "Regenerate section"}
                      </button>
                    </div>
                  )}
                  {!draft && item.saveable && (
                    <button type="button" className="btn btn-ghost btn-sm no-print" disabled={busy === item.id} onClick={() => saveTopic(item.id)}>
                      <Bookmark size={15} /> Save topic
                    </button>
                  )}
                </ReportSection>
              ))}
              {!draft && report.kind === "matrix" && (
                <form className="rewrite no-print" onSubmit={addColumn}>
                  <input className="form-control form-control-sm" maxLength={120} required placeholder="New column, for example Hardware used"
                    aria-label="New column name" value={column} onChange={(e) => setColumn(e.target.value)} />
                  <button type="submit" className="btn btn-ghost btn-sm" disabled={!!busy}>{busy === "column" ? "Filling…" : "Add column with AI"}</button>
                </form>
              )}
              {content.workflow?.length > 0 && (
                <section id="s-workflow" className="report-section">
                  <h2>Workflow</h2>
                  <ol className="workflow">
                    {content.workflow.map((step, i) => (
                      <li key={i}><span>{step}</span>{i < content.workflow.length - 1 && <ArrowRight size={16} aria-hidden="true" />}</li>
                    ))}
                  </ol>
                </section>
              )}
              <section id="s-sources" className="report-section">
                <h2>Sources</h2>
                <ul className="sources">
                  {report.sources.map((s) => (
                    <li key={s.n}>
                      <button type="button" className="cite" onClick={() => cite(s.n, null)}>P{s.n}</button>
                      <span className="break">{[s.title, s.authors, s.year].filter(Boolean).map((v) => String(v).replace(/\.$/, "")).join(". ")}. {s.filename}</span>
                    </li>
                  ))}
                </ul>
                <p className="small muted">AI can make mistakes. Check important findings against the cited pages.</p>
              </section>
            </article>
          </div>
        </>
      )}
    </div>
  );
}
