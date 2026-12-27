import { useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import { Link, useOutletContext } from "react-router-dom";
import TextareaAutosize from "react-textarea-autosize";
import { ArrowUp, Maximize2, Minus, Square, X } from "lucide-react";
import IconButton from "./IconButton";
import Markdown from "./Markdown";
import RecalloVisual3D from "./RecalloVisual3D";
import { api } from "../lib/api";
import "../styles/chat.css";
import "../node-chat.css";

const STARTERS = ["Explain this simply", "Give me a real-life example", "Quiz me on this"];
const EMPTY = { messages: [], input: "", loading: false, conversationId: null };
const EDGE = 8;

let nextId = 1;
const message = (type, text, note) => ({ id: nextId++, type, text, note });

const inside = (left, top, element) => ({
  left: Math.max(EDGE, Math.min(left, window.innerWidth - element.offsetWidth - EDGE)),
  top: Math.max(EDGE, Math.min(top, window.innerHeight - element.offsetHeight - EDGE)),
});

/** The floating orb. It stays on screen, can be dragged, and opens the chat when tapped. */
function ChatOrb({ title, unread, thinking, spot, setSpot, onOpen }) {
  const button = useRef(null);
  const drag = useRef(null);

  // Keep the orb on screen when the window shrinks or a phone is turned.
  useEffect(() => {
    const keepInside = () => setSpot((old) => old && inside(old.left, old.top, button.current));
    keepInside();
    window.addEventListener("resize", keepInside);
    return () => window.removeEventListener("resize", keepInside);
  }, [setSpot]);

  // Without this a quick flick counts as a scroll, and the browser ignores the next tap.
  useEffect(() => {
    const orb = button.current;
    const claim = (event) => event.preventDefault();
    orb.addEventListener("touchmove", claim, { passive: false });
    return () => orb.removeEventListener("touchmove", claim);
  }, []);

  const start = (event) => {
    if (event.button !== 0) return;
    const box = button.current.getBoundingClientRect();
    drag.current = { x: event.clientX, y: event.clientY, left: box.left, top: box.top, moved: false };
    button.current.setPointerCapture(event.pointerId);
  };
  const move = (event) => {
    const from = drag.current;
    if (!from || from.ended) return;
    const dx = event.clientX - from.x;
    const dy = event.clientY - from.y;
    if (!from.moved && Math.hypot(dx, dy) < 5) return;
    from.moved = true;
    setSpot(inside(from.left + dx, from.top + dy, button.current));
  };
  const end = () => { if (drag.current) drag.current.ended = true; };
  // Letting go after a drag also sends a click, which must not open the chat.
  const click = () => {
    const moved = drag.current?.moved;
    drag.current = null;
    if (!moved) onOpen();
  };

  const label = title ? `Open chat about ${title}${unread ? ", new answer" : ""}` : "Open Recallo chat";
  return (
    <button type="button" ref={button}
      className={`node-chat-logo ${thinking ? "thinking" : ""}`}
      style={spot ? { left: spot.left, top: spot.top, right: "auto", bottom: "auto" } : undefined}
      aria-label={label} title={label}
      onPointerDown={start} onPointerMove={move} onPointerUp={end} onPointerCancel={end} onClick={click}>
      <span className="node-chat-orb" aria-hidden="true"><RecalloVisual3D size={56} /></span>
      {unread && <span className="node-chat-dot" />}
    </button>
  );
}

/**
 * The Recallo chat over a mind map. `asked` is { mapId, nodeId, title } for the box being
 * asked about; until a box is picked the chat only asks the student to choose one.
 * With `orb` (the mind map page) the orb is always there: tapping it opens the chat, and
 * minimizing goes back to it. Elsewhere there is no orb, and closing just hides the chat.
 */
export default function NodeChat({ asked, orb = false }) {
  const { refreshHistory } = useOutletContext();
  const [chats, setChats] = useState({});
  const [minimized, setMinimized] = useState(true);
  const [unread, setUnread] = useState(false);
  const [orbSpot, setOrbSpot] = useState(null);
  const [windowSpot, setWindowSpot] = useState(null);
  const controllers = useRef({});
  const scroller = useRef(null);
  const field = useRef(null);
  const windowBox = useRef(null);
  const dragWindow = useRef(null);

  const key = asked ? `${asked.mapId}:${asked.nodeId}` : null;
  const chat = (key && chats[key]) || EMPTY;
  const { messages, input, loading, conversationId } = chat;

  const change = (id, update) => setChats((all) => {
    const old = all[id] ?? EMPTY;
    return { ...all, [id]: { ...old, ...(typeof update === "function" ? update(old) : update) } };
  });

  // Picking a box, even the same one again, opens the chat.
  useEffect(() => { if (asked) setMinimized(false); }, [asked]);

  const open = !minimized;
  useEffect(() => {
    if (!open) return;
    setUnread(false);
    // On a phone this would cover the answer with the keyboard.
    if (asked && window.matchMedia("(pointer: fine)").matches) field.current?.focus();
  }, [open, key]); // eslint-disable-line react-hooks/exhaustive-deps

  useEffect(() => {
    if (scroller.current) scroller.current.scrollTop = scroller.current.scrollHeight;
  }, [messages, loading, open]);

  // Lets a finished answer know whether the student can see it.
  const visibleKey = useRef(null);
  useEffect(() => { visibleKey.current = open ? key : null; }, [open, key]);

  useEffect(() => {
    const running = controllers.current;
    return () => Object.values(running).forEach((controller) => controller.abort());
  }, []);

  // Keep the open window on screen when the window shrinks or a phone is turned.
  useEffect(() => {
    const keepInside = () => setWindowSpot((old) => old && windowBox.current && inside(old.left, old.top, windowBox.current));
    window.addEventListener("resize", keepInside);
    return () => window.removeEventListener("resize", keepInside);
  }, []);

  const grabWindow = (event) => {
    if (event.button !== 0 || event.target.closest("button, a")) return;
    const box = windowBox.current.getBoundingClientRect();
    dragWindow.current = { x: event.clientX, y: event.clientY, left: box.left, top: box.top };
    event.currentTarget.setPointerCapture(event.pointerId);
  };
  const moveWindow = (event) => {
    const from = dragWindow.current;
    if (!from) return;
    setWindowSpot(inside(from.left + event.clientX - from.x, from.top + event.clientY - from.y, windowBox.current));
  };
  const releaseWindow = () => { dragWindow.current = null; };

  const send = async (text) => {
    if (!asked || !text || loading) return;
    const id = key;
    const controller = new AbortController();
    controllers.current[id] = controller;
    change(id, (old) => ({ messages: [...old.messages, message("user", text)], input: "", loading: true }));
    try {
      const reply = await api("/chat", {
        method: "POST",
        signal: controller.signal,
        body: { message: text, map_id: asked.mapId, node_id: asked.nodeId, conversation_id: conversationId ?? undefined },
      });
      change(id, (old) => ({
        messages: [...old.messages, message("ai", reply.response)], conversationId: reply.conversation_id,
      }));
      if (visibleKey.current === null) setUnread(true);
      refreshHistory();
    } catch (error) {
      const stopped = error.name === "AbortError";
      change(id, (old) => ({
        messages: [...old.messages, message("ai", stopped ? "Response stopped." : error.message, true)],
        input: stopped ? old.input : old.input || text,
      }));
    } finally {
      change(id, { loading: false });
    }
  };

  const minimize = () => setMinimized(true);
  const title = asked?.title;

  if (minimized && !orb) return null;

  return createPortal(minimized ? (
    <ChatOrb title={title} unread={unread} thinking={loading} spot={orbSpot} setSpot={setOrbSpot}
      onOpen={() => setMinimized(false)} />
  ) : (
    <section className="node-chat" role="dialog" aria-label={asked ? `Chat about ${title}` : "Recallo chat"}
      ref={windowBox} style={windowSpot ? { left: windowSpot.left, top: windowSpot.top, right: "auto", bottom: "auto" } : undefined}
      onKeyDown={(e) => { if (e.key === "Escape") minimize(); }}>
      <header className="node-chat-head" onPointerDown={grabWindow} onPointerMove={moveWindow}
        onPointerUp={releaseWindow} onPointerCancel={releaseWindow}>
        <div className="node-chat-title">
          <span className="small muted">{asked ? "Asking about" : "Recallo"}</span>
          <strong title={title}>{asked ? title : "Pick a box on the map"}</strong>
        </div>
        {conversationId && (
          <Link to={`/chat/${conversationId}`} className="icon-btn" onClick={minimize}
            aria-label="Open in full chat" title="Open in full chat">
            <Maximize2 size={16} />
          </Link>
        )}
        <IconButton label={orb ? "Minimize chat" : "Close chat"} onClick={minimize}>
          {orb ? <Minus size={18} /> : <X size={18} />}
        </IconButton>
      </header>

      <div className="node-chat-scroll" ref={scroller} aria-live="polite">
        {asked && messages.length === 0 && (
          <div className="node-chat-hello">
            <p className="muted">What would you like to know about <strong>{asked.title}</strong>?</p>
            {STARTERS.map((text) => (
              <button key={text} type="button" className="btn btn-sm btn-ghost" onClick={() => send(text)}>{text}</button>
            ))}
          </div>
        )}
        {!asked && (
          <div className="node-chat-hello">
            <p className="muted">Tap any box on the map and I will answer questions about it here.</p>
          </div>
        )}
        {messages.map((m) => m.type === "user" ? (
          <div key={m.id} className="bubble-row"><div className="bubble pre-wrap">{m.text}</div></div>
        ) : (
          <div key={m.id} className={`markdown node-chat-answer ${m.note ? "muted" : ""}`}><Markdown>{m.text}</Markdown></div>
        ))}
        {loading && <p className="thinking-text" role="status">Recallo is thinking<i /><i /><i /></p>}
      </div>

      <div className="composer node-chat-composer">
        <TextareaAutosize
          ref={field}
          minRows={1}
          maxRows={4}
          maxLength={8000}
          disabled={!asked}
          aria-label={asked ? `Ask about ${title}` : "Ask about a box on the map"}
          placeholder={asked ? "Ask about this box" : "Tap a box first"}
          value={input}
          onChange={(e) => key && change(key, { input: e.target.value })}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              send(input.trim());
            }
          }}
        />
        {loading ? (
          <button type="button" className="send stop" onClick={() => controllers.current[key]?.abort()} aria-label="Stop" title="Stop"><Square size={13} fill="currentColor" /></button>
        ) : (
          <button type="button" className="send" onClick={() => send(input.trim())} disabled={!asked || !input.trim()} aria-label="Send" title="Send"><ArrowUp size={18} /></button>
        )}
      </div>
    </section>
  ), document.body);
}
