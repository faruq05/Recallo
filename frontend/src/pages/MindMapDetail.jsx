import { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, Pencil, Trash2 } from "lucide-react";
import IconButton from "../components/IconButton";
import MindMap from "../components/MindMap";
import Spinner from "../components/Spinner";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export default function MindMapDetail() {
  const { mapId } = useParams();
  const navigate = useNavigate();
  const { notify, confirm } = useFeedback();
  const [map, setMap] = useState(null);
  const [title, setTitle] = useState(null);

  useEffect(() => {
    let current = true;
    setMap(null);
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

  const rename = async () => {
    const next = title?.trim();
    setTitle(null);
    if (!next || next === map.title) return;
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
        {title !== null ? (
          <input
            className="form-control form-control-sm"
            aria-label="Mind map title"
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
          <div className="me-auto text-break">
            <h4 className="mb-0">{map.title}</h4>
            {map.file_name && <span className="small text-white-50">From {map.file_name}</span>}
          </div>
        )}
        <IconButton label="Rename mind map" onClick={() => setTitle(map.title)}><Pencil size={18} /></IconButton>
        <IconButton label="Delete mind map" onClick={remove}><Trash2 size={18} /></IconButton>
      </div>
      <MindMap key={map.map_id} map={map} onChange={setMap} onAsk={(draft) => navigate("/chat", { state: { draft } })} />
    </div>
  );
}
