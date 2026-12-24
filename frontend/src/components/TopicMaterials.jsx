import { useCallback, useEffect, useState } from "react";
import { ExternalLink, Search, ThumbsUp } from "lucide-react";
import { api } from "../lib/api";
import "../styles/extras.css";

const watch = (id) => `https://www.youtube.com/watch?v=${encodeURIComponent(id)}`;
const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });

// A look-up costs free YouTube and AI quota, so the same one is never run twice at the same time.
const pending = new Map();
function fetchMaterials(topicId, title) {
  const key = `${topicId} ${title}`;
  if (!pending.has(key)) {
    pending.set(key, api(`/topics/${topicId}/materials`, { method: "POST" }).finally(() => pending.delete(key)));
  }
  return pending.get(key);
}

function length(seconds) {
  const h = Math.floor(seconds / 3600);
  const m = Math.floor((seconds % 3600) / 60);
  const s = String(seconds % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${s}` : `${m}:${s}`;
}

function Video({ video }) {
  return (
    <a href={watch(video.id)} target="_blank" rel="noopener noreferrer" className="video-card">
      <span className="video-thumb">
        <img src={`https://i.ytimg.com/vi/${encodeURIComponent(video.id)}/mqdefault.jpg`} alt="" loading="lazy" />
        <span className="video-length num">{length(video.seconds)}</span>
      </span>
      <span className="video-text">
        <span className="video-title">{video.title}</span>
        <span className="muted">{video.channel}</span>
        <span className="video-stats muted">
          {video.views !== null && <span>{compact.format(video.views)} views</span>}
          {video.likes !== null && <span aria-label={`${video.likes} likes`}><ThumbsUp size={12} /> {compact.format(video.likes)}</span>}
        </span>
        <span className="video-why">{video.why}</span>
      </span>
    </a>
  );
}

/** Videos for each concept a topic teaches, looked up the first time they are shown. */
export default function TopicMaterials({ topic, onDone }) {
  const [found, setFound] = useState(null);
  const [error, setError] = useState("");

  const load = useCallback(async () => {
    setError("");
    try {
      setFound({ ...(await fetchMaterials(topic.topic_id, topic.title)), title: topic.title });
    } catch (problem) {
      setError(problem.message);
    }
    onDone?.();
  }, [topic.topic_id, topic.title, onDone]);

  useEffect(() => { load(); }, [load]);

  if (error) {
    return <div role="alert">{error} <button type="button" className="text-link" onClick={load}>Try again</button></div>;
  }
  if (found?.title !== topic.title) {
    return <div role="status" className="row-flex muted"><span className="spinner-border spinner-border-sm" />Reading your notes and finding videos...</div>;
  }
  return (
    <div className="concepts">
      {!found.videos_enabled && <p className="muted small">Video previews are not set up yet, so each concept links to a YouTube search.</p>}
      {found.concepts.map((concept) => (
        <section key={concept.name} className="concept">
          <h3>{concept.name}</h3>
          {concept.keywords.length > 0 && (
            <ul className="concept-tags">
              {concept.keywords.map((word) => <li key={word} className="chip">{word}</li>)}
            </ul>
          )}
          {concept.videos.length > 0 && (
            <div className="video-grid">{concept.videos.map((video) => <Video key={video.id} video={video} />)}</div>
          )}
          {found.videos_enabled && concept.videos.length === 0 && <p className="muted small">No close video match right now.</p>}
          <a href={concept.search_url} target="_blank" rel="noopener noreferrer" className="study-link small">
            <Search size={14} /> Search YouTube <ExternalLink size={12} />
          </a>
        </section>
      ))}
    </div>
  );
}
