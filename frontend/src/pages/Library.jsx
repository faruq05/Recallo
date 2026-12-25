import { useCallback, useEffect, useState } from "react";
import { ExternalLink, FileSearch, FileText, Files, Pencil, Search, Trash2 } from "lucide-react";
import { Link } from "react-router-dom";
import EmptyState from "../components/EmptyState";
import IconButton from "../components/IconButton";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";
import "../styles/extras.css";

const KINDS = { chat: "Document chat", study: "Topics" };
const sizeOf = (bytes) => (bytes < 1024 * 1024 ? `${Math.max(1, Math.round(bytes / 1024))} KB` : `${(bytes / 1024 / 1024).toFixed(1)} MB`);

/** Every uploaded PDF: open, rename or delete it. */
export default function Library() {
  const { notify, confirm } = useFeedback();
  const [files, setFiles] = useState(null);
  const [editing, setEditing] = useState(null);
  const [search, setSearch] = useState("");

  const load = useCallback(async () => {
    try {
      setFiles(await api("/files"));
    } catch (error) {
      setFiles([]);
      notify(error.message, "danger");
    }
  }, [notify]);

  useEffect(() => { load(); }, [load]);

  const open = async (file) => {
    // Opened before the request, or the browser would block it as a pop-up.
    const tab = window.open("", "_blank");
    if (!tab) {
      notify("Allow pop-ups for Recallo to open files.", "warning");
      return;
    }
    try {
      // Files that were not PDFs open as the Markdown version that the AI read.
      const format = file.name.toLowerCase().endsWith(".pdf") ? "pdf" : "md";
      const { url } = await api(`/files/${file.id}/link?format=${format}`);
      tab.opener = null;
      tab.location.replace(url);
    } catch (error) {
      tab.close();
      notify(error.message, "danger");
    }
  };

  const rename = async () => {
    const { id, name } = editing;
    setEditing(null);
    const next = name.trim();
    if (!next || next === files.find((f) => f.id === id).name) return;
    try {
      await api(`/files/${id}`, { method: "PUT", body: { name: next } });
      await load();
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const remove = async (file) => {
    const also = file.topic_count
      ? ` Its ${file.topic_count} topic${file.topic_count === 1 ? "" : "s"} and their exam history will be deleted too.`
      : "";
    if (!(await confirm(`Delete "${file.name}"?${also}`))) return;
    try {
      await api(`/files/${file.id}`, { method: "DELETE" });
      setFiles((list) => list.filter((f) => f.id !== file.id));
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const shown = (files || []).filter((f) => f.name.toLowerCase().includes(search.trim().toLowerCase()));

  return (
    <div className="page narrow">
      <header className="page-head">
        <div>
          <h1>PDF Library</h1>
          <p>Every PDF you have uploaded. Open, rename or delete it.</p>
        </div>
        {files?.length > 0 && (
          <label className="search">
            <Search size={17} />
            <input type="search" className="form-control" aria-label="Search files" placeholder="Search by name"
              value={search} onChange={(e) => setSearch(e.target.value)} />
          </label>
        )}
      </header>
        {files === null ? <Spinner label="Loading files" /> : files.length === 0 ? (
          <EmptyState icon={Files} title="No PDFs yet" text="PDFs you upload in the chat or in Topics appear here.">
            <Link to="/topics" className="btn btn-cs">Go to topics</Link>
          </EmptyState>
        ) : (
          <>
            {shown.length === 0 && <EmptyState icon={FileSearch} title="No match" text="No file has that name." />}
            <ul className="stack" style={{ gap: ".6rem" }}>
              {shown.map((file, index) => (
                <li key={file.id} className="panel library-row rise" style={{ "--i": Math.min(index, 8) }}>
                  <span className="icon-tile"><FileText size={20} /></span>
                  <div className="library-main">
                    {editing?.id === file.id ? (
                      <input className="form-control form-control-sm" aria-label="File name" maxLength={200} autoFocus
                        value={editing.name} onChange={(e) => setEditing({ id: file.id, name: e.target.value })}
                        onBlur={rename}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") e.target.blur();
                          if (e.key === "Escape") setEditing(null);
                        }} />
                    ) : (
                      <strong className="break">{file.name}</strong>
                    )}
                    <span className="small muted">
                      {[KINDS[file.kind], new Date(file.created_at).toLocaleDateString(),
                        file.size ? sizeOf(file.size) : "No stored copy",
                        file.topic_count ? `${file.topic_count} topic${file.topic_count === 1 ? "" : "s"}` : ""]
                        .filter(Boolean).join(" · ")}
                    </span>
                  </div>
                  <div className="library-actions">
                    {file.size > 0 && (
                      <IconButton label={`Open ${file.name}`} onClick={() => open(file)}><ExternalLink size={18} /></IconButton>
                    )}
                    <IconButton label={`Rename ${file.name}`} onClick={() => setEditing({ id: file.id, name: file.name })}>
                      <Pencil size={18} />
                    </IconButton>
                    <IconButton className="danger" label={`Delete ${file.name}`} onClick={() => remove(file)}><Trash2 size={18} /></IconButton>
                  </div>
                </li>
              ))}
            </ul>
          </>
        )}
    </div>
  );
}
