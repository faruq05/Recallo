import { useState } from "react";
import { ChevronDown, ChevronUp, Pencil, Trash2 } from "lucide-react";
import IconButton from "./IconButton";
import StudyMaterials from "./StudyMaterials";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

/** A topic with rename, delete and summary. Page-specific parts go in `children`. */
export default function TopicCard({ topic, badge, date, onRenamed, onDeleted, children }) {
  const { notify, confirm } = useFeedback();
  const [title, setTitle] = useState(null);
  const [showSummary, setShowSummary] = useState(false);

  const rename = async () => {
    const next = title?.trim();
    setTitle(null);
    if (!next || next === topic.title) return;
    try {
      await read(supabase.from("topics").update({ title: next }).eq("topic_id", topic.topic_id));
      onRenamed(topic.topic_id, next);
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const remove = async () => {
    if (!(await confirm(`Delete the topic "${topic.title}" and its exam history?`))) return;
    try {
      await read(supabase.from("topics").delete().eq("topic_id", topic.topic_id));
      onDeleted(topic.topic_id);
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  return (
    <div className="card topic_card text-white h-100">
      <div className="card-body d-flex flex-column">
        <div className="topic_status d-flex justify-content-between align-items-center mb-3">
          <span className={`badge m-0 ${badge === "Weak" ? "badge-weak" : badge === "Ongoing" ? "" : "badge-completed"}`}>{badge}</span>
          <span className="small">{date}</span>
        </div>
        <div className="d-flex justify-content-between align-items-start gap-2 mb-2">
          {title !== null ? (
            <input
              className="form-control form-control-sm"
              aria-label="Topic title"
              maxLength={200}
              autoFocus
              value={title}
              onChange={(e) => setTitle(e.target.value)}
              onBlur={rename}
              onKeyDown={(e) => {
                if (e.key === "Enter") e.target.blur();
                if (e.key === "Escape") setTitle(null);
              }}
            />
          ) : (
            <h5 className="card-title mb-0">{topic.title}</h5>
          )}
          <div className="d-flex">
            <IconButton label="Rename topic" onClick={() => setTitle(topic.title)}><Pencil size={18} /></IconButton>
            <IconButton label="Delete topic" onClick={remove}><Trash2 size={18} /></IconButton>
          </div>
        </div>
        <button
          type="button"
          className="btn btn-sm w-100 p-0 d-flex justify-content-between align-items-center text-white mt-2"
          aria-expanded={showSummary}
          onClick={() => setShowSummary((v) => !v)}
        >
          Topic Summary {showSummary ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
        </button>
        {showSummary && <div className="card-topic-summary small mt-2">{topic.topic_summary || "No summary available."}</div>}
        <StudyMaterials topic={topic} />
        <div className="mt-auto pt-3">{children}</div>
      </div>
    </div>
  );
}
