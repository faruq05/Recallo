import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronsDownUp, ChevronsUpDown, Maximize, Minus, Plus, ZoomIn, ZoomOut } from "lucide-react";
import IconButton from "./IconButton";
import { read } from "../lib/data";
import { foldable, formatMinutes, layout, minutesOf, NODE, stepsOf } from "../lib/mindmap";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";
import "../mindmap.css";

const COLORS = ["#edb437", "#5bc0be", "#f28f6b", "#9b8cf2", "#7fc97f", "#ef7fa9", "#6cb2f0"];
const MIN_SCALE = 0.4;
const MAX_SCALE = 1.6;
const clamp = (value) => Math.min(MAX_SCALE, Math.max(MIN_SCALE, value));

/** An interactive mind map: drag to move, zoom, fold branches, open a step and tick it off. */
export default function MindMap({ map, onChange, onAsk }) {
  const { notify } = useFeedback();
  const root = useMemo(() => ({ id: 0, title: map.title, note: map.prompt, children: map.branches }), [map]);
  const [folded, setFolded] = useState(() => new Set(foldable(map.branches, true)));
  const [selectedId, setSelectedId] = useState(null);
  const [scale, setScale] = useState(1);
  const [saving, setSaving] = useState(false);
  const canvas = useRef(null);
  const drag = useRef(null);
  const focusPoint = useRef(null);

  const { nodes, width, height } = useMemo(() => layout(root, folded), [root, folded]);
  const done = useMemo(() => new Set(map.done_steps), [map.done_steps]);
  const isDone = (node) => stepsOf(node).every((id) => done.has(id));
  const selected = nodes.find((n) => n.node.id === selectedId)?.node;
  const percent = Math.round((done.size / map.step_count) * 100);

  const fit = useCallback((smallest = MIN_SCALE) => {
    const box = canvas.current;
    const next = Math.min(1, Math.max(smallest, Math.min(box.clientWidth / width, box.clientHeight / height)));
    const middle = nodes[0].y + NODE.height / 2;
    focusPoint.current = { scale: next, x: 0, y: middle, left: 0, top: box.clientHeight / 2 };
    setScale(next);
    // Covers the case where the scale did not change.
    box.scrollTo(0, middle * next - box.clientHeight / 2);
  }, [nodes, width, height]);

  // Show the whole map at first if it stays readable, otherwise start at the title.
  const fitted = useRef(false);
  useLayoutEffect(() => {
    if (fitted.current) return;
    fitted.current = true;
    fit(0.7);
  }, [fit]);

  // Zooming keeps the same point of the map in the same place on screen.
  const zoom = useCallback((factor, left, top) => {
    const box = canvas.current;
    const atLeft = left ?? box.clientWidth / 2;
    const atTop = top ?? box.clientHeight / 2;
    setScale((old) => {
      const next = clamp(old * factor);
      focusPoint.current = {
        scale: next, x: (box.scrollLeft + atLeft) / old, y: (box.scrollTop + atTop) / old, left: atLeft, top: atTop,
      };
      return next;
    });
  }, []);

  useLayoutEffect(() => {
    const point = focusPoint.current;
    if (point?.scale !== scale) return;
    focusPoint.current = null;
    canvas.current.scrollTo(point.x * scale - point.left, point.y * scale - point.top);
  }, [scale]);

  // Ctrl + wheel, which is also what a trackpad pinch sends. React cannot cancel wheel events itself.
  useEffect(() => {
    const box = canvas.current;
    const wheel = (event) => {
      if (!event.ctrlKey && !event.metaKey) return;
      event.preventDefault();
      const area = box.getBoundingClientRect();
      zoom(Math.exp(-event.deltaY / 300), event.clientX - area.left, event.clientY - area.top);
    };
    box.addEventListener("wheel", wheel, { passive: false });
    return () => box.removeEventListener("wheel", wheel);
  }, [zoom]);

  // Touch screens already scroll the canvas, so only the mouse needs dragging.
  const startDrag = (event) => {
    if (event.pointerType !== "mouse" || event.button !== 0) return;
    const box = canvas.current;
    drag.current = { x: event.clientX, y: event.clientY, left: box.scrollLeft, top: box.scrollTop, moved: false };
  };
  const moveDrag = (event) => {
    const start = drag.current;
    if (!start || start.ended) return;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    if (!start.moved && Math.hypot(dx, dy) < 5) return;
    if (!start.moved) canvas.current.setPointerCapture(event.pointerId);
    start.moved = true;
    canvas.current.scrollTo(start.left - dx, start.top - dy);
  };
  const endDrag = () => { if (drag.current) drag.current.ended = true; };
  const swallowDragClick = (event) => {
    if (drag.current?.moved) event.stopPropagation();
    drag.current = null;
  };

  const toggleFold = (id) =>
    setFolded((old) => {
      const next = new Set(old);
      if (!next.delete(id)) next.add(id);
      return next;
    });

  const toggleDone = async (node) => {
    const next = new Set(done);
    const finished = isDone(node);
    for (const id of stepsOf(node)) {
      if (finished) next.delete(id);
      else next.add(id);
    }
    const before = map.done_steps;
    const done_steps = [...next].sort((a, b) => a - b);
    onChange({ ...map, done_steps });
    setSaving(true);
    try {
      await read(supabase.from("mind_maps").update({ done_steps }).eq("map_id", map.map_id));
    } catch (error) {
      onChange({ ...map, done_steps: before });
      notify(error.message, "danger");
    } finally {
      setSaving(false);
    }
  };

  const minutes = selected ? minutesOf(selected) : 0;

  return (
    <div className="mindmap">
      <div className="mindmap-bar">
        <div className="mindmap-progress">
          <div className="progress" role="progressbar" aria-label="Plan progress" aria-valuenow={percent} aria-valuemin="0" aria-valuemax="100">
            <div className="progress-bar" style={{ width: `${percent}%` }} />
          </div>
          <span className="small text-nowrap">{done.size} of {map.step_count} steps done</span>
        </div>
        <div className="d-flex">
          <IconButton label="Open all branches" onClick={() => setFolded(new Set())}><ChevronsUpDown size={18} /></IconButton>
          <IconButton label="Close all branches" onClick={() => setFolded(new Set(foldable(map.branches)))}><ChevronsDownUp size={18} /></IconButton>
          <IconButton label="Zoom out" onClick={() => zoom(1 / 1.2)}><ZoomOut size={18} /></IconButton>
          <IconButton label="Zoom in" onClick={() => zoom(1.2)}><ZoomIn size={18} /></IconButton>
          <IconButton label="Fit to screen" onClick={() => fit()}><Maximize size={18} /></IconButton>
        </div>
      </div>

      <div
        className="mindmap-canvas"
        ref={canvas}
        onPointerDown={startDrag}
        onPointerMove={moveDrag}
        onPointerUp={endDrag}
        onPointerCancel={endDrag}
        onClickCapture={swallowDragClick}
      >
        <div className="mindmap-sizer" style={{ width: width * scale, height: height * scale }}>
          <div className="mindmap-stage" style={{ width, height, transform: `scale(${scale})` }}>
            <svg width={width} height={height} aria-hidden="true">
              {nodes.filter((n) => n.parent).map((n) => {
                const x1 = n.parent.x + NODE.width;
                const y1 = n.parent.y + NODE.height / 2;
                const y2 = n.y + NODE.height / 2;
                const middle = (x1 + n.x) / 2;
                return (
                  <path key={n.node.id} d={`M${x1} ${y1} C${middle} ${y1} ${middle} ${y2} ${n.x} ${y2}`}
                    stroke={COLORS[n.branch % COLORS.length]} />
                );
              })}
            </svg>
            {nodes.map(({ node, depth, branch, x, y }) => (
              <div
                key={node.id}
                className={`mindmap-node depth-${depth} ${node.id === selectedId ? "selected" : ""} ${isDone(node) ? "done" : ""}`}
                style={{ left: x, top: y, width: NODE.width, height: NODE.height, "--branch": COLORS[branch % COLORS.length] }}
              >
                <button type="button" className="mindmap-title" title={node.title} aria-pressed={node.id === selectedId}
                  onClick={() => setSelectedId(node.id === selectedId ? null : node.id)}>
                  {isDone(node) && <Check size={16} className="flex-shrink-0" aria-label="Done" />}
                  <span>{node.title}</span>
                </button>
                {depth > 0 && node.children.length > 0 && (
                  <button type="button" className="mindmap-fold" aria-expanded={!folded.has(node.id)}
                    aria-label={`${folded.has(node.id) ? "Open" : "Close"} ${node.title}`} onClick={() => toggleFold(node.id)}>
                    {folded.has(node.id) ? <Plus size={14} /> : <Minus size={14} />}
                  </button>
                )}
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="mindmap-detail" aria-live="polite">
        {selected ? (
          <>
            <h5 className="mb-1 text-break">{selected.title}</h5>
            {minutes > 0 && <p className="small text-white-50 mb-1">About {formatMinutes(minutes)}</p>}
            {selected.note && <p className="mb-2 pre-wrap text-break">{selected.note}</p>}
            <div className="d-flex flex-wrap gap-2">
              <button type="button" className="btn btn-sm btn-answer" disabled={saving} onClick={() => toggleDone(selected)}>
                {isDone(selected) ? "Mark as not done" : selected.children.length ? "Mark all as done" : "Mark as done"}
              </button>
              <button type="button" className="btn btn-sm btn-outline-light"
                onClick={() => onAsk(`Teach me about "${selected.title}"${selected.id ? ` as part of "${map.title}"` : ""}.`)}>
                Ask Recallo about this
              </button>
            </div>
          </>
        ) : (
          <p className="mb-0 text-white-50">Choose a box to see what to do and tick it off. Drag to move around the map.</p>
        )}
      </div>
    </div>
  );
}
