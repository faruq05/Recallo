import { Link } from "react-router-dom";
import { Network, Plus, Trash2 } from "lucide-react";
import EmptyState from "../components/EmptyState";
import IconButton from "../components/IconButton";
import Loaded from "../components/Loaded";
import { Ring } from "../components/Meter";
import { read } from "../lib/data";
import { formatDay } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";
import { useFeedback } from "../context/FeedbackContext";

const loadMaps = () => read(supabase.from("mind_maps").select("map_id, title, prompt, file_name, step_count, done_steps, created_at")
  .order("created_at", { ascending: false }));

export default function MindMaps() {
  const { notify, confirm } = useFeedback();
  const state = useLoad(loadMaps);

  const remove = async (map) => {
    if (!(await confirm(`Delete the mind map "${map.title}"?`))) return;
    try {
      await read(supabase.from("mind_maps").delete().eq("map_id", map.map_id));
      state.setData((list) => list.filter((m) => m.map_id !== map.map_id));
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const create = <Link to="/chat" state={{ mode: "mindmap" }} className="btn btn-cs"><Plus size={18} /> New mind map</Link>;
  return (
    <div className="page">
      <header className="page-head">
        <div><h1>Mind Maps</h1><p>Visual study plans you can explore, tick off and ask about.</p></div>
        {state.data?.length > 0 && create}
      </header>
      <Loaded state={state} label="Loading mind maps">
        {(maps) => maps.length === 0 ? (
          <EmptyState icon={Network} title="No mind maps yet" text="Describe what you want to study, or upload a PDF, and Recallo draws the plan.">{create}</EmptyState>
        ) : (
          <div className="card-grid">
            {maps.map((map, i) => {
              const percent = Math.round((map.done_steps.length / map.step_count) * 100);
              return (
                <article className="panel lift map-card rise" style={{ "--i": Math.min(i, 8) }} key={map.map_id}>
                  <div className="row-flex between" style={{ alignItems: "flex-start" }}>
                    <Ring value={percent} size={58} width={6} tone={percent === 100 ? "good" : ""}><span className="small num">{percent}%</span></Ring>
                    <IconButton label={`Delete ${map.title}`} className="danger position-relative z-2" onClick={() => remove(map)}><Trash2 size={17} /></IconButton>
                  </div>
                  <h2 className="break"><Link to={`/mindmaps/${map.map_id}`} className="stretched-link">{map.title}</Link></h2>
                  <p className="small muted clamp">{map.file_name || map.prompt.slice(0, 160)}</p>
                  <div className="row-flex between small muted push-down">
                    <span>{map.done_steps.length} of {map.step_count} steps done</span><span>{formatDay(map.created_at)}</span>
                  </div>
                </article>
              );
            })}
          </div>
        )}
      </Loaded>
    </div>
  );
}
