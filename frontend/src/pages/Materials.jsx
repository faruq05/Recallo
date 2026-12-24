import { useCallback, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, BookX, FileText } from "lucide-react";
import EmptyState from "../components/EmptyState";
import Loaded from "../components/Loaded";
import TopicMaterials from "../components/TopicMaterials";
import { read, TOPIC_FIELDS } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";

// One topic at a time, so the free AI and YouTube limits are not hit all at once.
function Sections({ topics }) {
  const [ready, setReady] = useState(1);
  return topics.map((topic, i) => (
    <section key={topic.topic_id} className="panel mt-3 study-materials">
      <h2 className="panel-title">{topic.title}</h2>
      {i < ready
        ? <Section topic={topic} index={i} onReady={setReady} />
        : <p className="muted small">Waiting for the topic above...</p>}
    </section>
  ));
}

function Section({ topic, index, onReady }) {
  const done = useCallback(() => onReady((n) => Math.max(n, index + 2)), [index, onReady]);
  return <TopicMaterials topic={topic} onDone={done} />;
}

export default function Materials() {
  const { fileId } = useParams();
  const load = useCallback(
    () => read(supabase.from("topics").select(TOPIC_FIELDS).eq("file_id", fileId).order("created_at").order("topic_id")),
    [fileId],
  );
  const state = useLoad(load);

  return (
    <div className="page">
      <Link to="/topics" className="back-link"><ArrowLeft size={16} /> Back to topics</Link>
      <Loaded state={state} label="Loading study materials">
        {(topics) => (topics.length === 0 ? (
          <EmptyState icon={BookX} title="No topics here" text="They may have been deleted.">
            <Link to="/topics" className="btn btn-cs">See all topics</Link>
          </EmptyState>
        ) : (
          <>
            <header className="page-head">
              <div>
                <h1>Study Materials</h1>
                <p className="row-flex break"><FileText size={16} />{topics[0].file_name}</p>
              </div>
            </header>
            <Sections key={fileId} topics={topics} />
          </>
        ))}
      </Loaded>
    </div>
  );
}
