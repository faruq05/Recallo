import { useState } from "react";
import { ChevronDown, ChevronUp, ExternalLink, Search } from "lucide-react";
import { api } from "../lib/api";
import "../materials.css";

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
      <button type="button" className="btn btn-sm w-100 p-0 d-flex justify-content-between align-items-center text-white mt-2"
        aria-expanded={open} onClick={toggle}>
        Study Materials {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
      </button>
      {open && (
        <div className="card-topic-summary study-materials small mt-2">
          {error ? (
            <div role="alert">
              {error} <button type="button" className="link-btn text-warning" onClick={load}>Try again</button>
            </div>
          ) : !found ? (
            <div role="status"><span className="spinner-border spinner-border-sm me-2" />Finding videos...</div>
          ) : (
            <ul className="list-unstyled mb-0">
              {found.videos.map((video) => (
                <li key={video.id}>
                  <a href={watch(video.id)} target="_blank" rel="noopener noreferrer" className="study-video">
                    <img src={`https://i.ytimg.com/vi/${encodeURIComponent(video.id)}/mqdefault.jpg`} alt="" loading="lazy" />
                    <span>
                      <span className="study-title">{video.title}</span>
                      <span className="d-block text-white-50">{video.channel}</span>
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
