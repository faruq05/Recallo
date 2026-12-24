import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, Trash2 } from "lucide-react";
import EditableTitle from "../components/EditableTitle";
import IconButton from "../components/IconButton";
import MindMap from "../components/MindMap";
import NodeChat from "../components/NodeChat";
import Spinner from "../components/Spinner";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export default function MindMapDetail() {
  const { mapId } = useParams();
  const navigate = useNavigate();
  const { notify, confirm } = useFeedback();
  const [map, setMap] = useState(null);
  // The box being asked about in the small chat window.
  const [asked, setAsked] = useState(null);

  useEffect(() => {
    let current = true;
    setMap(null);
    setAsked(null);
    read(supabase.from("mind_maps").select("*").eq("map_id", mapId).maybeSingle())
      .then((found) => {
        if (!current) return;
        if (!found) throw new Error("That mind map was not found.");
        setMap(found);
      })
      .catch((error) => {
        if (!current) return;
        notify(error.message, "danger");
        navigate("/mindmaps", { replace: true });
      });
    return () => { current = false; };
  }, [mapId, navigate, notify]);

  const rename = async (next) => {
    try {
      await read(supabase.from("mind_maps").update({ title: next }).eq("map_id", mapId));
      setMap((old) => ({ ...old, title: next }));
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const remove = async () => {
    if (!(await confirm(`Delete the mind map "${map.title}"?`))) return;
    try {
      await read(supabase.from("mind_maps").delete().eq("map_id", mapId));
      navigate("/mindmaps", { replace: true });
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  if (!map) return <Spinner label="Loading mind map" />;
  return (
    <div className="mindmap-page">
      <div className="d-flex align-items-center gap-2 mb-3">
        <Link to="/mindmaps" className="icon-btn" aria-label="All mind maps" title="All mind maps"><ArrowLeft /></Link>
        <div className="me-auto break">
          <EditableTitle title={map.title} label="Mind map" as="h1" onSave={rename} />
          {map.file_name && <span className="small muted">From {map.file_name}</span>}
        </div>
        <IconButton label="Delete mind map" className="danger" onClick={remove}><Trash2 size={18} /></IconButton>
      </div>
      <MindMap key={map.map_id} map={map} onChange={setMap} onAsk={setAsked} />
      <NodeChat asked={asked} onClose={() => setAsked(null)} />
    </div>
  );
}
