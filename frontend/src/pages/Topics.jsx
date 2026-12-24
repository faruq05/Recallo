import { useCallback, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { FileText, FileUp, FolderArchive, PlayCircle, Search, SearchX, Timer, X } from "lucide-react";
import EmptyState from "../components/EmptyState";
import FileUpload from "../components/FileUpload";
import IconButton from "../components/IconButton";
import Loaded from "../components/Loaded";
import { Meter } from "../components/Meter";
import TopicCard from "../components/TopicCard";
import { api, uploadPdf } from "../lib/api";
import { byFile, read, topicsQuery } from "../lib/data";
import { formatDay, formatScore, toneOf } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";
import { useTopicActions } from "../lib/useTopicActions";
import { useFeedback } from "../context/FeedbackContext";

const FILTERS = ["All", "Ongoing", "Weak", "Completed"];

async function loadTopics() {
  // Mark overdue topics first. The list still loads if this fails.
  await api("/reviews/refresh", { method: "POST" }).catch(() => {});
  const [topics, reviews] = await Promise.all([
    read(topicsQuery("not_archived")),
    read(supabase.from("user_topic_review_features").select("topic_id, latest_score")),
  ]);
  const scores = new Map(reviews.map((r) => [r.topic_id, r.latest_score]));
  return topics.map((t) => ({ ...t, score: scores.get(t.topic_id) ?? null }));
}

export default function Topics() {
  const navigate = useNavigate();
  const { notify } = useFeedback();
  const { archive } = useTopicActions();
  const state = useLoad(loadTopics);
  const { setData, reload } = state;
  const [uploading, setUploading] = useState(null);
  const [adding, setAdding] = useState(false);
  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState("All");

  const upload = async (file) => {
    setUploading(file.name);
    try {
      const result = await uploadPdf("/topics", file);
      notify(result.message);
      setAdding(false);
      await reload();
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setUploading(null);
    }
  };

  const archiveWhere = async (column, value, question) => {
    if (await archive(column, value, question)) setData((list) => list.filter((t) => t[column] !== value));
  };
  const renamed = useCallback((id, title) => setData((list) => list.map((t) => (t.topic_id === id ? { ...t, title } : t))), [setData]);
  const deleted = useCallback((id) => setData((list) => list.filter((t) => t.topic_id !== id)), [setData]);

  const empty = state.data?.length === 0;

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Study Topics</h1>
          <p>Upload a PDF and Recallo splits it into topics you can read, test and master.</p>
        </div>
        {state.data?.length > 0 && (
          <div className="page-actions">
            <label className="search">
              <Search size={17} />
              <input type="search" className="form-control" placeholder="Search topics" aria-label="Search topics" value={search} onChange={(e) => setSearch(e.target.value)} />
            </label>
            <button type="button" className={`btn ${adding ? "btn-ghost" : "btn-cs"}`} aria-expanded={adding} disabled={!!uploading} onClick={() => setAdding((v) => !v)}>
              {adding ? <><X size={18} /> Close</> : <><FileUp size={18} /> Upload PDF</>}
            </button>
          </div>
        )}
      </header>

      {uploading ? (
        <div className="panel hero-glow uploading rise" role="status">
          <span className="icon-tile big"><FileText size={32} /></span>
          <h2 className="break">Reading {uploading}</h2>
          <p className="muted">Finding the main ideas and writing a summary for each. This can take a minute.</p>
          <div className="busy-bar" />
        </div>
      ) : (adding || empty) && <div className="rise"><FileUpload large onFile={upload} /></div>}

      <Loaded state={state} label="Loading topics" cards={6}>
        {(topics) => {
          if (!topics.length) return !uploading && <p className="muted text-center mt-4">No topics yet. Your first PDF gets you started.</p>;
          const shown = topics.filter((t) => (filter === "All" || t.topic_status === filter)
            && `${t.title} ${t.file_name}`.toLowerCase().includes(search.toLowerCase()));
          return (
            <>
              <div className="filter-row" role="group" aria-label="Filter by status">
                <div className="segmented">
                  {FILTERS.map((name) => (
                    <button key={name} type="button" className={filter === name ? "active" : ""} aria-pressed={filter === name} onClick={() => setFilter(name)}>
                      {name} <span className="num">{name === "All" ? topics.length : topics.filter((t) => t.topic_status === name).length}</span>
                    </button>
                  ))}
                </div>
              </div>
              {shown.length === 0 && (
                <EmptyState icon={SearchX} title="No matching topics" text="Try another word, or show every topic again.">
                  <button type="button" className="btn btn-ghost" onClick={() => { setSearch(""); setFilter("All"); }}>Show all topics</button>
                </EmptyState>
              )}
              {byFile(shown).map((group) => (
                <section key={group.fileId}>
                  <div className="group-head">
                    <h2><FileText size={20} />{group.fileName}</h2>
                    <div className="row-flex wrap">
                      <Link to={`/materials/${group.fileId}`} className="btn btn-sm btn-ghost">
                        <PlayCircle size={16} /> Study materials
                      </Link>
                      <button type="button" className="btn btn-sm btn-ghost"
                        onClick={() => archiveWhere("file_id", group.fileId, `Archive all topics under "${group.fileName}"?`)}>
                        <FolderArchive size={16} /> Archive module
                      </button>
                    </div>
                  </div>
                  <div className="card-grid">
                    {group.topics.map((topic, i) => (
                      <div className="rise" style={{ "--i": Math.min(i, 8) }} key={topic.topic_id}>
                        <TopicCard topic={topic} badge={topic.topic_status} date={formatDay(topic.created_at)} onRenamed={renamed} onDeleted={deleted}>
                          <div className="row-flex between small muted mb-2">
                            <span>Latest score</span>
                            <span className="num">{topic.score === null ? "Not tested yet" : `${formatScore(topic.score)}/10`}</span>
                          </div>
                          <Meter value={(topic.score ?? 0) * 10} tone={toneOf(topic.score ?? 0)} label={`Latest score for ${topic.title}`} />
                          <div className="row-flex between mt-3">
                            <button type="button" className="btn btn-sm btn-cs" onClick={() => navigate(`/exam?topic=${topic.topic_id}`)}>
                              <Timer size={16} /> Take exam
                            </button>
                            <IconButton label="Archive topic" onClick={() => archiveWhere("topic_id", topic.topic_id, "Archive this topic?")}>
                              <FolderArchive size={18} />
                            </IconButton>
                          </div>
                        </TopicCard>
                      </div>
                    ))}
                  </div>
                </section>
              ))}
            </>
          );
        }}
      </Loaded>
    </div>
  );
}
