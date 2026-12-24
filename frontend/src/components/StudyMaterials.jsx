import { useState } from "react";
import { ChevronDown, ExternalLink, PlayCircle, Search } from "lucide-react";
import { api } from "../lib/api";
import "../styles/extras.css";

const watch = (id) => `https://www.youtube.com/watch?v=${encodeURIComponent(id)}`;

/** YouTube videos for a topic, looked up the first time the panel is opened. */
export default function StudyMaterials({ topic }) {
  const [open, setOpen] = useState(false);
  const [found, setFound] = useState(null);
  const [error, setError] = useState("");

  const load = async () => {
    setError("");
    try {
      const materials = await api(`/topics/${topic.topic_id}/materials`, { method: "POST" });
      setFound({ ...materials, title: topic.title });
    } catch (problem) {
      setError(problem.message);
    }
  };

  const toggle = () => {
    // A renamed topic is looked up again.
    if (!open && found?.title !== topic.title) {
      setFound(null);
      load();
    }
    setOpen(!open);
  };

  return (
    <>
      <button type="button" className="materials-toggle" aria-expanded={open} onClick={toggle}>
        <PlayCircle size={17} /> Study Materials <ChevronDown size={16} className="chevron" />
      </button>
      {open && (
        <div className="study-materials small rise">
          {error ? (
            <div role="alert">
              {error} <button type="button" className="text-link" onClick={load}>Try again</button>
            </div>
          ) : !found ? (
            <div role="status" className="row-flex muted"><span className="spinner-border spinner-border-sm" />Finding videos...</div>
          ) : (
            <ul>
              {found.videos.map((video) => (
                <li key={video.id}>
                  <a href={watch(video.id)} target="_blank" rel="noopener noreferrer" className="study-video">
                    <img src={`https://i.ytimg.com/vi/${encodeURIComponent(video.id)}/mqdefault.jpg`} alt="" loading="lazy" />
                    <span>
                      <span className="study-title">{video.title}</span>
                      <span className="study-channel muted">{video.channel}</span>
                    </span>
                  </a>
                </li>
              ))}
              {found.searches.map((search) => (
                <li key={search.url}>
                  <a href={search.url} target="_blank" rel="noopener noreferrer" className="study-link">
                    <Search size={14} /> {search.label} on YouTube <ExternalLink size={12} />
                  </a>
                </li>
              ))}
            </ul>
          )}
        </div>
      )}
    </>
  );
}
