import { useCallback, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import {
  ArrowLeft, CircleAlert, CircleCheck, ExternalLink, FileText, FolderSearch, LoaderCircle, Pencil, RefreshCw,
  Trash2, Upload, UploadCloud,
} from "lucide-react";
import ContainerModal from "../components/ContainerModal";
import EmptyState from "../components/EmptyState";
import IconButton from "../components/IconButton";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useLoad } from "../lib/useLoad";
import { count, day, FEATURES, featureOf, ICONS, MAX_PAPER_BYTES, MAX_SELECTED, openPaper, uploadPaper } from "../lib/research";
import { useFeedback } from "../context/FeedbackContext";
import "../styles/research.css";

export default function ResearchContainer() {
  const { containerId } = useParams();
  const load = useCallback(() => api(`/research/containers/${containerId}`), [containerId]);
  const { data, setData, error, reload } = useLoad(load);
  const { notify, confirm } = useFeedback();
  const navigate = useNavigate();
  const [editing, setEditing] = useState(false);
  const [uploads, setUploads] = useState([]);
  const [selected, setSelected] = useState([]);
  const [dragging, setDragging] = useState(false);
  const [newestFirst, setNewestFirst] = useState(true);
  const [renaming, setRenaming] = useState(null);
  const input = useRef(null);
  const busy = uploads.some((u) => u.state === "uploading" || u.state === "waiting");

  const patch = (id, changes) => setUploads((list) => list.map((u) => (u.id === id ? { ...u, ...changes } : u)));

  const upload = async (files) => {
    if (busy) return notify("Wait for the current upload to finish.", "warning");
    const queue = [...files].map((file, index) => ({
      id: `${Date.now()}-${index}`, file, name: file.name, percent: 0, state: "waiting",
      error: !/\.pdf$/i.test(file.name) ? "Only PDF files are supported."
        : file.size > MAX_PAPER_BYTES ? "Larger than 10 MB." : file.size === 0 ? "The file is empty." : "",
    }));
    setUploads(queue.map((u) => (u.error ? { ...u, state: "failed" } : u)));
    for (const item of queue.filter((u) => !u.error)) {
      patch(item.id, { state: "uploading" });
      try {
        const paper = await uploadPaper(containerId, item.file, (percent) => patch(item.id, { percent }));
        patch(item.id, { state: "done" });
        setData((d) => ({ ...d, papers: [...d.papers, paper] }));
      } catch (problem) {
        patch(item.id, { state: "failed", error: problem.message });
      }
    }
  };

  const drop = (e) => {
    e.preventDefault();
    setDragging(false);
    if (e.dataTransfer.files.length) upload(e.dataTransfer.files);
  };

  const attempt = async (work) => {
    try {
      await work();
    } catch (problem) {
      notify(problem.message, "danger");
    }
  };

  if (error) {
    return (
      <div className="page">
        <EmptyState icon={FolderSearch} title="Could not open this container" text={error.message}>
          <Link to="/research" className="btn btn-cs">Back to Research Workspace</Link>
        </EmptyState>
      </div>
    );
  }
  if (!data) return <Spinner label="Opening the container" />;

  const { container, papers, reports, saved_topics: topics } = data;
  const Icon = ICONS[container.icon] || ICONS.flask;
  const chosen = selected.filter((id) => papers.some((p) => p.id === id));

  const toggle = (id) => setSelected((list) => (list.includes(id) ? list.filter((x) => x !== id) : [...list, id]));
  const start = (kind) => navigate(`/research/${containerId}/new/${kind}`, { state: { papers: chosen } });

  const removeContainer = async () => {
    if (!(await confirm(`Delete "${container.name}" with all its papers, reports and saved topics?`))) return;
    attempt(async () => {
      await api(`/research/containers/${containerId}`, { method: "DELETE" });
      navigate("/research");
    });
  };
  const removePaper = async (paper) => {
    if (!(await confirm(`Remove "${paper.title}"? Reports already made stay, but their links to this PDF stop working.`, "Remove"))) return;
    attempt(async () => {
      await api(`/research/papers/${paper.id}`, { method: "DELETE" });
      await reload();
    });
  };
  const removeReport = async (report) => {
    if (!(await confirm(`Delete the report "${report.title}"?`))) return;
    attempt(async () => {
      await api(`/research/reports/${report.id}`, { method: "DELETE" });
      await reload();
    });
  };
  const regenerate = (report) => attempt(async () => {
    const made = await api(`/research/reports/${report.id}/regenerate`, { method: "POST" });
    navigate(`/research/reports/${made.id}`);
  });
  const rename = () => {
    const { id, title } = renaming;
    setRenaming(null);
    if (title.trim()) attempt(async () => {
      await api(`/research/reports/${id}`, { method: "PUT", body: { title } });
      await reload();
    });
  };

  const ordered = newestFirst ? reports : [...reports].reverse();

  return (
    <div className="page">
      <Link to="/research" className="back-link"><ArrowLeft size={17} /> Back to Research Workspace</Link>
      <header className="page-head">
        <div>
          <div className="row-flex">
            <span className="icon-tile"><Icon size={22} /></span>
            <h1 className="break">{container.name}</h1>
          </div>
          <p><strong>Subject:</strong> {container.subject}</p>
          <p className="break">{container.description}</p>
          <p className="small">
            {[count(papers.length, "paper"), container.field, container.keywords].filter(Boolean).join(" · ")}
          </p>
        </div>
        <div className="page-actions">
          <button type="button" className="btn btn-ghost" onClick={() => setEditing(true)}><Pencil size={16} /> Edit container</button>
          <IconButton className="danger" label="Delete container" onClick={removeContainer}><Trash2 size={18} /></IconButton>
        </div>
      </header>

      <input ref={input} type="file" accept="application/pdf,.pdf" multiple hidden
        onChange={(e) => { if (e.target.files.length) upload(e.target.files); e.target.value = ""; }} />

      <section aria-label="Papers" onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
        onDragLeave={(e) => { if (!e.currentTarget.contains(e.relatedTarget)) setDragging(false); }} onDrop={drop}>
        {papers.length === 0 ? (
          <button type="button" className={`dropzone ${dragging ? "over" : ""}`} onClick={() => input.current.click()}>
            <span className="icon-tile big"><UploadCloud size={34} /></span>
            <h2>Upload your research papers</h2>
            <p>Drag and drop research PDFs here or browse your files to begin your research.</p>
            <span className="btn btn-cs">Browse files</span>
            <span className="small muted">PDF with selectable text, up to 10 MB and 150 pages each.</span>
          </button>
        ) : (
          <>
            <div className="group-head">
              <h2><FileText size={20} /> Paper library</h2>
              <div className="page-actions">
                <span className="small muted">{chosen.length ? `${chosen.length} selected` : "Select papers to analyze"}</span>
                <button type="button" className="text-link small"
                  onClick={() => setSelected(chosen.length ? [] : papers.slice(0, MAX_SELECTED).map((p) => p.id))}>
                  {chosen.length ? "Clear selection" : "Select all"}
                </button>
                <button type="button" className="btn btn-cs btn-sm" disabled={busy} onClick={() => input.current.click()}>
                  <Upload size={16} /> Upload More Papers
                </button>
              </div>
            </div>
            <ul className={`stack paper-list ${dragging ? "over" : ""}`}>
              {papers.map((paper) => (
                <li key={paper.id} className={`panel paper-row ${chosen.includes(paper.id) ? "chosen" : ""}`}>
                  <input type="checkbox" className="form-check-input" checked={chosen.includes(paper.id)}
                    onChange={() => toggle(paper.id)} aria-label={`Select ${paper.title}`} />
                  <div className="paper-main">
                    <strong className="break">{paper.title}</strong>
                    <span className="small muted break">
                      {[paper.authors, paper.year, count(paper.page_count, "page"), `Uploaded ${day(paper.created_at)}`].filter(Boolean).join(" · ")}
                    </span>
                    <span className="small muted break">{paper.filename}</span>
                  </div>
                  <span className="chip good"><CircleCheck size={14} /> Ready</span>
                  <div className="paper-actions">
                    <IconButton label={`View PDF ${paper.title}`} onClick={() => attempt(() => openPaper(paper.id))}><ExternalLink size={18} /></IconButton>
                    <IconButton className="danger" label={`Remove ${paper.title}`} onClick={() => removePaper(paper)}><Trash2 size={18} /></IconButton>
                  </div>
                </li>
              ))}
            </ul>
          </>
        )}
      </section>

      {uploads.length > 0 && (
        <ul className="stack uploads" aria-live="polite">
          {uploads.map((item) => (
            <li key={item.id} className={`panel upload-row ${item.state}`}>
              {item.state === "failed" ? <CircleAlert size={18} /> : item.state === "done" ? <CircleCheck size={18} />
                : <LoaderCircle size={18} className="spinning" />}
              <div className="paper-main">
                <span className="break">{item.name}</span>
                <span className="small muted">
                  {item.state === "failed" ? item.error : item.state === "done" ? "Added" : item.state === "waiting" ? "Waiting"
                    : item.percent < 100 ? `Uploading ${item.percent}%` : "Reading the pages…"}
                </span>
                {item.state === "uploading" && <div className="meter" style={{ "--value": item.percent }}><span /></div>}
              </div>
            </li>
          ))}
          {!busy && <li><button type="button" className="text-link small" onClick={() => setUploads([])}>Clear list</button></li>}
        </ul>
      )}

      <div className="group-head"><h2>Research features</h2></div>
      <div className="card-grid feature-grid">
        {FEATURES.map((feature) => {
          const made = reports.filter((r) => r.kind === feature.kind).length;
          return (
            <article key={feature.kind} className="panel feature-card lift">
              <span className="icon-tile"><feature.icon size={22} /></span>
              <h3>{feature.name}</h3>
              <p className="muted">{feature.text}</p>
              <div className="row-flex feature-foot">
                <span className="small muted">{made ? count(made, "report") : "No reports yet"}</span>
                <button type="button" className="btn btn-ghost btn-sm" disabled={papers.length < feature.min}
                  onClick={() => start(feature.kind)}>
                  Generate
                </button>
              </div>
              {papers.length < feature.min && <p className="small muted">Upload {count(feature.min, "paper")} to use this.</p>}
            </article>
          );
        })}
      </div>

      <div className="group-head">
        <h2>Report history</h2>
        {reports.length > 1 && (
          <button type="button" className="text-link small" onClick={() => setNewestFirst((v) => !v)}>
            {newestFirst ? "Newest first" : "Oldest first"}
          </button>
        )}
      </div>
      {reports.length === 0 && <p className="muted">Reports you generate are saved here.</p>}
      {FEATURES.filter((f) => reports.some((r) => r.kind === f.kind)).map((feature) => {
        const group = ordered.filter((r) => r.kind === feature.kind);
        return (
          <details key={feature.kind} className="panel history-group" open>
            <summary><feature.icon size={18} /> {featureOf(feature.kind).short} <span className="chip">{count(group.length, "report")}</span></summary>
            <ul>
              {group.map((report) => (
                <li key={report.id} className="history-row">
                  <div className="paper-main">
                    {renaming?.id === report.id ? (
                      <input className="form-control form-control-sm" aria-label="Report title" maxLength={200} autoFocus
                        value={renaming.title} onChange={(e) => setRenaming({ id: report.id, title: e.target.value })}
                        onBlur={rename} onKeyDown={(e) => {
                          if (e.key === "Enter") e.target.blur();
                          if (e.key === "Escape") setRenaming(null);
                        }} />
                    ) : (
                      <Link to={`/research/reports/${report.id}`} className="break">{report.title}</Link>
                    )}
                    <span className="small muted break">
                      {day(report.created_at)} · {report.sources.map((s) => s.title).join("; ")}
                    </span>
                  </div>
                  {report.status !== "ready" && <span className="chip gold">Unfinished</span>}
                  <div className="paper-actions">
                    <IconButton label={`Rename ${report.title}`} onClick={() => setRenaming({ id: report.id, title: report.title })}><Pencil size={16} /></IconButton>
                    <IconButton label={`Regenerate ${report.title}`} onClick={() => regenerate(report)}><RefreshCw size={16} /></IconButton>
                    <IconButton className="danger" label={`Delete ${report.title}`} onClick={() => removeReport(report)}><Trash2 size={16} /></IconButton>
                  </div>
                </li>
              ))}
            </ul>
          </details>
        );
      })}

      {topics.length > 0 && (
        <>
          <div className="group-head"><h2>Saved topics</h2></div>
          <div className="stack">
            {topics.map((topic) => (
              <details key={topic.id} className="panel history-group">
                <summary>{topic.title}</summary>
                <p className="small muted">{topic.data.meta.map(([k, v]) => `${k}: ${v}`).join(" · ")}</p>
                <pre className="saved-topic">{topic.data.markdown.replace(/\*\*/g, "")}</pre>
                <p className="small muted">Papers: {topic.data.sources.map((s) => `[P${s.n}] ${s.title}`).join("; ")}</p>
                <button type="button" className="btn btn-ghost btn-sm" onClick={() => attempt(async () => {
                  await api(`/research/topics/${topic.id}`, { method: "DELETE" });
                  await reload();
                })}>Remove from saved</button>
              </details>
            ))}
          </div>
        </>
      )}

      {editing && (
        <ContainerModal container={container} onClose={() => setEditing(false)}
          onSaved={() => { setEditing(false); reload(); }} />
      )}
    </div>
  );
}
