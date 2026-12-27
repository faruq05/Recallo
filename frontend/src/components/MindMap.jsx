import { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";
import { Check, ChevronsDownUp, ChevronsUpDown, Maximize, Minus, Plus, RotateCcw, ZoomIn, ZoomOut } from "lucide-react";
import IconButton from "./IconButton";
import { Meter } from "./Meter";
import { read } from "../lib/data";
import { arrange, foldable, formatMinutes, layout, longLayout, minutesOf, NODE, stepsOf } from "../lib/mindmap";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";
import "../mindmap.css";

const COLORS = ["#edb437", "#5bc0be", "#f28f6b", "#9b8cf2", "#7fc97f", "#ef7fa9", "#6cb2f0"];
const MIN_SCALE = 0.4;
const MAX_SCALE = 1.6;
const clamp = (value) => Math.min(MAX_SCALE, Math.max(MIN_SCALE, value));

// Where the student has moved boxes is remembered on this device.
const PHONE = "(max-width: 575px)";
const storageKey = (mapId) => `recallo-map-layout-${mapId}`;
const savedOffsets = (mapId) => {
  try {
    return JSON.parse(localStorage.getItem(storageKey(mapId))) || {};
  } catch {
    return {};
  }
};

/** The line from a box to one under it: curved to a main branch, elbowed to a step. */
function link(from, to, depth, long) {
  if (long) {
    const x = from.x + NODE.width;
    const y1 = from.y + NODE.height / 2;
    const y2 = to.y + NODE.height / 2;
    const middle = (x + to.x) / 2;
    return `M${x} ${y1} C${middle} ${y1} ${middle} ${y2} ${to.x} ${y2}`;
  }
  const bottom = from.y + NODE.height;
  const trunk = from.x + 14;
  const middleY = to.y + NODE.height / 2;
  if (depth > 1 && to.x >= trunk && middleY >= bottom) return `M${trunk} ${bottom} V${middleY} H${to.x}`;
  const x1 = from.x + NODE.width / 2;
  const x2 = to.x + NODE.width / 2;
  const half = (bottom + to.y) / 2;
  return `M${x1} ${bottom} C${x1} ${half} ${x2} ${half} ${x2} ${to.y}`;
}

/** An interactive mind map: drag the boxes or the background, zoom, fold branches, open a step and tick it off. */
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
  const [offsets, setOffsets] = useState(() => savedOffsets(map.map_id));
  const nodeDrag = useRef(null);

  // Phones get the long left-to-right map, which scrolls with a swipe; wider screens get the tree.
  const [long, setLong] = useState(() => window.matchMedia(PHONE).matches);
  useEffect(() => {
    const phone = window.matchMedia(PHONE);
    const change = () => setLong(phone.matches);
    phone.addEventListener("change", change);
    return () => phone.removeEventListener("change", change);
  }, []);

  const tree = useMemo(() => (long ? longLayout : layout)(root, folded), [root, folded, long]);
  const { nodes, width, height } = useMemo(
    () => (long ? arrange(tree.nodes, {}, NODE.longPad) : arrange(tree.nodes, offsets)),
    [tree, offsets, long],
  );
  const done = useMemo(() => new Set(map.done_steps), [map.done_steps]);
  const isDone = (node) => stepsOf(node).every((id) => done.has(id));
  const selected = nodes.find((n) => n.node.id === selectedId)?.node;
  const percent = Math.round((done.size / map.step_count) * 100);

  const fit = useCallback((smallest = MIN_SCALE) => {
    const box = canvas.current;
    const next = Math.min(1, Math.max(smallest, Math.min(box.clientWidth / width, box.clientHeight / height)));
    // Keep the title in view: halfway down the long map, or centred above the tree.
    const point = long
      ? { x: 0, y: nodes[0].y + NODE.height / 2, left: 0, top: box.clientHeight / 2 }
      : { x: nodes[0].x + NODE.width / 2, y: 0, left: box.clientWidth / 2, top: 0 };
    focusPoint.current = { scale: next, ...point };
    setScale(next);
    // Covers the case where the scale did not change.
    box.scrollTo(point.x * next - point.left, point.y * next - point.top);
  }, [nodes, width, height, long]);

  // Show the whole map at first if it stays readable, otherwise start at the title.
  // Done again when the screen changes enough to need it, such as a turned tablet.
  const [boxWidth, setBoxWidth] = useState(0);
  useEffect(() => {
    const box = canvas.current;
    const watch = new ResizeObserver(() =>
      setBoxWidth((old) => (Math.abs(box.clientWidth - old) > 80 ? box.clientWidth : old)));
    watch.observe(box);
    return () => watch.disconnect();
  }, []);
  const fitted = useRef("");
  useLayoutEffect(() => {
    const shape = `${long}:${boxWidth}`;
    if (fitted.current === shape) return;
    fitted.current = shape;
    fit(0.7);
  }, [fit, long, boxWidth]);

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

  const grabNode = (event, item) => {
    event.stopPropagation();
    drag.current = null;
    if (long || event.button !== 0 || event.target.closest(".mindmap-fold")) return;
    // The subtree moves together, so none of it may leave the left or top edge.
    const under = new Set([item.node.id]);
    let left = item.x;
    let top = item.y;
    for (const other of nodes) {
      if (!other.parent || !under.has(other.parent.node.id)) continue;
      under.add(other.node.id);
      left = Math.min(left, other.x);
      top = Math.min(top, other.y);
    }
    nodeDrag.current = {
      id: item.node.id, x: event.clientX, y: event.clientY, left, top,
      from: offsets[item.node.id] ?? { x: 0, y: 0 }, moved: false,
    };
  };
  const moveNode = (event) => {
    const start = nodeDrag.current;
    if (!start || start.ended) return;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    if (!start.moved) {
      if (Math.hypot(dx, dy) < 5) return;
      event.currentTarget.setPointerCapture(event.pointerId);
      start.moved = true;
    }
    start.to = {
      x: start.from.x + Math.max(-start.left, dx / scale),
      y: start.from.y + Math.max(-start.top, dy / scale),
    };
    setOffsets((old) => ({ ...old, [start.id]: start.to }));
  };
  const dropNode = () => {
    const start = nodeDrag.current;
    if (!start || start.ended) return;
    start.ended = true;
    if (!start.moved) return;
    try {
      localStorage.setItem(storageKey(map.map_id), JSON.stringify({ ...offsets, [start.id]: start.to }));
    } catch {
      // Storage can be full or blocked; the boxes still stay put until the page is left.
    }
  };
  // Letting go after a drag also sends a click, which must not select the box.
  const swallowNodeClick = (event) => {
    if (nodeDrag.current?.moved) event.stopPropagation();
    nodeDrag.current = null;
  };

  const resetLayout = () => {
    setOffsets({});
    try {
      localStorage.removeItem(storageKey(map.map_id));
    } catch {
      // Nothing was saved if storage is blocked.
    }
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
    <div className={`mindmap ${long ? "mindmap-long" : ""}`}>
      <div className="mindmap-bar">
        <div className="mindmap-progress">
          <Meter value={percent} label="Plan progress" />
          <span className="small text-nowrap">{done.size} of {map.step_count} steps done</span>
        </div>
        <div className="d-flex">
          <IconButton label="Open all branches" onClick={() => setFolded(new Set())}><ChevronsUpDown size={18} /></IconButton>
          <IconButton label="Close all branches" onClick={() => setFolded(new Set(foldable(map.branches)))}><ChevronsDownUp size={18} /></IconButton>
          <IconButton label="Zoom out" onClick={() => zoom(1 / 1.2)}><ZoomOut size={18} /></IconButton>
          <IconButton label="Zoom in" onClick={() => zoom(1.2)}><ZoomIn size={18} /></IconButton>
          <IconButton label="Fit to screen" onClick={() => fit()}><Maximize size={18} /></IconButton>
          {!long && (
            <IconButton label="Reset box positions" disabled={!Object.keys(offsets).length} onClick={resetLayout}><RotateCcw size={18} /></IconButton>
          )}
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
              {nodes.filter((n) => n.parent).map((n) => (
                <path key={n.node.id} d={link(n.parent, n, n.depth, long)} stroke={COLORS[n.branch % COLORS.length]} />
              ))}
            </svg>
            {nodes.map((item) => {
              const { node, depth, branch, x, y } = item;
              return (
                <div
                  key={node.id}
                  onPointerDown={(event) => grabNode(event, item)}
                  onPointerMove={moveNode}
                  onPointerUp={dropNode}
                  onPointerCancel={dropNode}
                  onClickCapture={swallowNodeClick}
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
              );
            })}
          </div>
        </div>
      </div>

      <div className="mindmap-detail" aria-live="polite">
        {selected ? (
          <>
            <h5 className="mb-1 text-break">{selected.title}</h5>
            {minutes > 0 && <p className="small muted mb-1">About {formatMinutes(minutes)}</p>}
            {selected.note && <p className="mb-2 pre-wrap text-break">{selected.note}</p>}
            <div className="d-flex flex-wrap gap-2">
              <button type="button" className="btn btn-sm btn-answer" disabled={saving} onClick={() => toggleDone(selected)}>
                {isDone(selected) ? "Mark as not done" : selected.children.length ? "Mark all as done" : "Mark as done"}
              </button>
              <button type="button" className="btn btn-sm btn-ghost"
                onClick={() => onAsk({ mapId: map.map_id, nodeId: selected.id, title: selected.title })}>
                Ask Recallo about this
              </button>
            </div>
          </>
        ) : (
          <p className="mb-0 muted">Choose a box to see what to do and tick it off. {long ? "Swipe to move around the map." : "Drag boxes to arrange them, or drag the background to move around."}</p>
        )}
      </div>
    </div>
  );
}
