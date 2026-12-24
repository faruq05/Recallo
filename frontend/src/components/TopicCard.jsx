import { Link } from "react-router-dom";
import { Trash2 } from "lucide-react";
import EditableTitle from "./EditableTitle";
import IconButton from "./IconButton";
import StudyMaterials from "./StudyMaterials";
import { useTopicActions } from "../lib/useTopicActions";

const TONES = { Weak: "bad", Ongoing: "gold", Completed: "good", Strong: "good" };

/** A topic with rename, delete and summary. Page-specific parts go in `children`. */
export default function TopicCard({ topic, badge, date, onRenamed, onDeleted, children }) {
  const { rename, remove } = useTopicActions();
  return (
    <article className="panel lift topic-card">
      <div className="row-flex between">
        <span className={`chip ${TONES[badge] ?? ""}`}>{badge}</span>
        <span className="small muted">{date}</span>
      </div>
      <div className="row-flex between" style={{ alignItems: "flex-start" }}>
        <EditableTitle title={topic.title} label="Topic"
          onSave={async (title) => { if (await rename(topic, title)) onRenamed(topic.topic_id, title); }}>
          <Link to={`/topics/${topic.topic_id}`}>{topic.title}</Link>
        </EditableTitle>
        <IconButton label="Delete topic" className="danger" onClick={async () => { if (await remove(topic)) onDeleted(topic.topic_id); }}>
          <Trash2 size={16} />
        </IconButton>
      </div>
      <p className="clamp muted">{topic.topic_summary || "No summary available."}</p>
      <StudyMaterials topic={topic} />
      <div className="topic-card-foot">{children}</div>
    </article>
  );
}
