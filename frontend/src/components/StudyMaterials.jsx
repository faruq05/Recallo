import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowRight, ChevronDown, PlayCircle } from "lucide-react";
import TopicMaterials from "./TopicMaterials";

/** The videos for one topic, folded away until asked for. */
export default function StudyMaterials({ topic }) {
  const [open, setOpen] = useState(false);
  return (
    <>
      <button type="button" className="materials-toggle" aria-expanded={open} onClick={() => setOpen(!open)}>
        <PlayCircle size={17} /> Study Materials <ChevronDown size={16} className="chevron" />
      </button>
      {open && (
        <div className="study-materials rise">
          <TopicMaterials topic={topic} />
          <Link to={`/materials/${topic.file_id}`} className="text-link small">All videos for this PDF <ArrowRight size={14} /></Link>
        </div>
      )}
    </>
  );
}
