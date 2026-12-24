import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import { Network, Trash2 } from "lucide-react";
import IconButton from "../components/IconButton";
import Spinner from "../components/Spinner";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export default function MindMaps() {
  const { notify, confirm } = useFeedback();
  const [maps, setMaps] = useState(null);

  useEffect(() => {
    read(supabase.from("mind_maps").select("map_id, title, prompt, file_name, step_count, done_steps, created_at")
      .order("created_at", { ascending: false }))
      .then(setMaps)
      .catch((error) => {
        setMaps([]);
        notify(error.message, "danger");
      });
  }, [notify]);

  const remove = async (map) => {
    if (!(await confirm(`Delete the mind map "${map.title}"?`))) return;
    try {
      await read(supabase.from("mind_maps").delete().eq("map_id", map.map_id));
      setMaps((list) => list.filter((m) => m.map_id !== map.map_id));
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  return (
    <div className="page">
      <div className="container">
        <div className="d-flex flex-wrap justify-content-between align-items-center gap-3 mb-4">
          <h2 className="grad_text mb-0">Mind Maps</h2>
          <Link to="/chat" state={{ mode: "mindmap" }} className="btn btn-cs">New mind map</Link>
        </div>
        {maps === null ? <Spinner label="Loading mind maps" /> : maps.length === 0 ? (
          <div className="text-center mt-5">
            <Network size={100} strokeWidth={0.5} className="no_arcicon mb-3" />
            <h3>No mind maps yet.</h3>
            <p className="text-white-50">Describe what you want to study, or upload a PDF, and Recallo draws the plan.</p>
          </div>
        ) : (
          <div className="row g-3">
            {maps.map((map) => {
              const percent = Math.round((map.done_steps.length / map.step_count) * 100);
              return (
                <div className="col-sm-6 col-xl-4" key={map.map_id}>
                  <div className="card topic_card text-white h-100">
                    <div className="card-body d-flex flex-column">
                      <div className="d-flex justify-content-between align-items-start gap-2 mb-2">
                        <Link to={`/mindmaps/${map.map_id}`} className="mindmap-card stretched-link">
                          <h5 className="card-title mb-0 text-break">{map.title}</h5>
                        </Link>
                        <IconButton label={`Delete ${map.title}`} className="position-relative z-2" onClick={() => remove(map)}>
                          <Trash2 size={18} />
                        </IconButton>
                      </div>
                      <div className="small text-white-50 text-break mb-3">{map.file_name || map.prompt.slice(0, 120)}</div>
                      <div className="mt-auto d-flex justify-content-between small">
                        <span>{percent}% done</span>
                        <span>{new Date(map.created_at).toLocaleDateString()}</span>
                      </div>
                    </div>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
