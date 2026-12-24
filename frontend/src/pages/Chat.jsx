import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useOutletContext, useParams } from "react-router-dom";
import Markdown from "../components/Markdown";
import { ArrowRight, Check, Copy, FileText, Pencil, Pin } from "lucide-react";
import ChatInput from "../components/ChatInput";
import IconButton from "../components/IconButton";
import MindMap from "../components/MindMap";
import NodeChat from "../components/NodeChat";
import { PinsPanel, SelectionPin } from "../components/Pins";
import { findRange } from "../lib/highlight";
import RecalloVisual3D from "../components/RecalloVisual3D";
import { api, uploadPdf } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import { useFeedback } from "../context/FeedbackContext";
import { firstName } from "../lib/person";
import "../styles/chat.css";

let nextId = 1;

/** Ways to start, by mode. Choosing one fills the message box, ready to finish. */
const STARTERS = {
  chat: [
    ["Explain it simply", "Explain osmosis like I’m seeing it for the first time."],
    ["Quiz me", "Ask me 5 quick questions about cell division, one at a time."],
    ["Plan my evening", "I have two hours tonight and a physics test tomorrow. How should I study?"],
  ],
  document: [
    ["Summarize it", "Give me a summary of this document."],
    ["Find what matters", "What are the most important ideas in this document?"],
    ["Test me", "Create practice questions from this document."],
  ],
  mindmap: [
    ["Plan a week", "I have 7 days and one hour a day to learn organic chemistry basics."],
    ["Break down a topic", "Map out photosynthesis from the big picture to the details."],
    ["Revise for an exam", "I have 3 days to revise linear algebra. Focus on eigenvalues."],
  ],
};

function CopyButton({ text }) {
  const [copied, setCopied] = useState(false);
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1500);
    } catch { /* the browser refused; the text can still be selected */ }
  };
  return <IconButton label={copied ? "Copied" : "Copy answer"} onClick={copy}>{copied ? <Check size={16} className="good" /> : <Copy size={16} />}</IconButton>;
}

const message = (type, text, extra) => ({ id: nextId++, type, text, ...extra });

export default function Chat() {
  const { conversationId } = useParams();
  const { user, loading: authLoading } = useAuth();
  const { refreshHistory } = useOutletContext();
  const { notify } = useFeedback();
  const navigate = useNavigate();
  // Other pages can open the chat in a mode or with a question already typed.
  const { state: opened } = useLocation();

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState(opened?.draft ?? "");
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  // True while a saved conversation is being fetched.
  const [opening, setOpening] = useState(false);
  const [mode, setMode] = useState(opened?.mode ?? "chat");
  const [documents, setDocuments] = useState([]);
  const [fileId, setFileId] = useState("");
  const [showPins, setShowPins] = useState(false);
  // The mind map box being asked about in the small chat window.
  const [asked, setAsked] = useState(null);
  // The pin being opened, until its message is on screen.
  const [jump, setJump] = useState(null);
  const controller = useRef(null);
  const scroller = useRef(null);
  // The conversation whose messages are already on screen.
  const shownId = useRef(null);

  useEffect(() => {
    if (conversationId === shownId.current) return;
    shownId.current = conversationId;
    controller.current?.abort();
    setMessages([]);
    setOpening(false);
    if (!conversationId || !user) return;
    setOpening(true);
    api(`/conversations/${conversationId}/logs`)
      .then((logs) => {
        if (shownId.current !== conversationId) return;
        setMessages(logs.flatMap((l) => [
          message("user", l.user_message, { logId: l.message_id }),
          message("ai", l.response_message, { logId: l.message_id }),
        ]));
      })
      .catch((error) => {
        notify(error.message, "danger");
        navigate("/chat", { replace: true });
      })
      .finally(() => { if (shownId.current === conversationId) setOpening(false); });
  }, [conversationId, user, navigate, notify]);

  useEffect(() => {
    if (user) api("/documents").then(setDocuments).catch(() => setDocuments([]));
    else if (!authLoading) setMode("chat");
  }, [user, authLoading]);

  useEffect(() => {
    if (scroller.current && !jump) scroller.current.scrollTop = scroller.current.scrollHeight;
    // eslint-disable-next-line react-hooks/exhaustive-deps -- finishing a jump must not scroll away from it
  }, [messages, loading]);

  useEffect(() => {
    if (!jump) return;
    const found = scroller.current?.querySelector(
      `[data-pin-message="${CSS.escape(jump.message_id)}"][data-pin-role="${jump.role}"]`);
    if (!found) return;
    const range = findRange(found, jump.text);
    // Browsers without custom highlights still outline the message.
    if (range && window.Highlight) CSS.highlights.set("pinned", new window.Highlight(range));
    const bubble = found.closest(".bubble-row, .answer-row");
    (range?.startContainer.parentElement ?? bubble).scrollIntoView({ block: "center" });
    bubble.classList.add("pin-target");
    setJump(null);
    setTimeout(() => {
      bubble.classList.remove("pin-target");
      window.CSS?.highlights?.delete("pinned");
    }, 4000);
  }, [jump, messages]);

  const openPin = (pin) => {
    setShowPins(false);
    setJump(pin);
    if (pin.conversation_id !== conversationId) navigate(`/chat/${pin.conversation_id}`);
  };

  // A chosen document is enough for a mind map. Everything else needs a message.
  const canSend = !!input.trim() || (mode === "mindmap" && !!fileId);

  const makeMap = async () => {
    const prompt = input.trim();
    const file = documents.find((d) => d.id === fileId);
    const request = [prompt, file && `Document: ${file.name}`].filter(Boolean).join("\n\n");
    setMessages((list) => [...list, message("user", request, { note: true, draft: prompt })]);
    setInput("");
    setLoading(true);
    controller.current = new AbortController();
    try {
      const map = await api("/mindmaps", {
        method: "POST", signal: controller.current.signal, body: { prompt, file_id: file?.id },
      });
      setMessages((list) => [...list, message("map", "", { note: true, map })]);
    } catch (error) {
      const stopped = error.name === "AbortError";
      setMessages((list) => [...list, message("ai", stopped
        ? "Stopped. If the mind map was almost ready, you may still find it in Mind Maps."
        : error.message, { note: true })]);
      if (!stopped) setInput(prompt);
    } finally {
      setLoading(false);
    }
  };

  const updateMap = (map) =>
    setMessages((list) => list.map((m) => (m.map?.map_id === map.map_id ? { ...m, map } : m)));

  const send = async () => {
    if (!canSend || loading) return;
    if (mode === "mindmap") return makeMap();
    const text = input.trim();
    // Signed-out chats are not saved, so the browser sends the recent turns itself.
    const history = user
      ? undefined
      : messages.filter((m) => !m.note).slice(-16).map((m) => ({
          role: m.type === "user" ? "user" : "assistant",
          content: m.text,
        }));

    const mine = message("user", text);
    setMessages((list) => [...list, mine]);
    setInput("");
    setLoading(true);
    controller.current = new AbortController();
    try {
      const reply = await api("/chat", {
        method: "POST",
        signal: controller.current.signal,
        body: {
          message: text,
          mode,
          conversation_id: conversationId,
          file_id: mode === "document" && fileId ? fileId : undefined,
          history,
        },
      });
      const logId = reply.message_id;
      setMessages((list) => [
        ...list.map((m) => (m.id === mine.id ? { ...m, logId } : m)),
        message("ai", reply.response, { logId }),
      ]);
      if (reply.conversation_id) {
        if (!conversationId) {
          shownId.current = reply.conversation_id;
          navigate(`/chat/${reply.conversation_id}`, { replace: true });
        }
        refreshHistory();
      }
    } catch (error) {
      const stopped = error.name === "AbortError";
      setMessages((list) => [...list, message("ai", stopped ? "Response stopped." : error.message, { note: true })]);
      if (!stopped) setInput(text);
    } finally {
      setLoading(false);
    }
  };

  const upload = async (file) => {
    if (!user) {
      notify("Sign in to upload documents.", "warning");
      return;
    }
    setUploading(true);
    try {
      const saved = await uploadPdf("/documents", file);
      setDocuments((list) => [saved, ...list]);
      setFileId(saved.id);
      const forMap = mode === "mindmap";
      if (!forMap) setMode("document");
      setMessages((list) => [...list, message("ai", `**${saved.name}** is ready. ${forMap ? "Say what the mind map should focus on, or just press send." : "Ask me anything about it."}`, { note: true })]);
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setUploading(false);
    }
  };

  const edit = (id) => {
    const found = messages.find((m) => m.id === id);
    if (found) setInput(found.draft ?? found.text);
  };

  const name = firstName(user);
  const blank = messages.length === 0 && !loading && !uploading && !opening;

  return (
    <div className="chat-page">
      {user && (
        <button type="button" className="btn btn-sm btn-ghost pins-button" onClick={() => setShowPins(true)}>
          <Pin size={14} /> Pins
        </button>
      )}
      <div className="chat-scroll" ref={scroller}>
        <div className="chat-column">
          {blank && (
            <div className="chat-hello rise">
              <RecalloVisual3D />
              <h1><span className="grad_text">Hello{name ? `, ${name}` : ""}!</span> What are we learning?</h1>
              {!user && !authLoading && (
                <p className="muted">You can chat without an account. <Link to="/signin" className="text-link">Sign in</Link> to save chats and study your documents.</p>
              )}
              <div className="starters" key={mode}>
                {STARTERS[mode].map(([title, text], i) => (
                  <button key={title} type="button" className="panel lift rise" style={{ "--i": i + 1 }} onClick={() => setInput(text)}>
                    <strong>{title}<ArrowRight size={16} /></strong>
                    <span className="small muted">{text}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {opening && [1, 2].map((n) => (
            <div key={n} role="status" aria-label="Loading conversation">
              <div className="skeleton mine-skeleton" /><div className="skeleton answer-skeleton" />
            </div>
          ))}

          {messages.map((m) => m.type === "map" ? (
            <div key={m.id} className="chat-map rise">
              <div className="row-flex wrap between mb-2">
                <strong>Your mind map is ready and saved in Mind Maps.</strong>
                <Link to={`/mindmaps/${m.map.map_id}`} className="text-link">Open full page <ArrowRight size={16} /></Link>
              </div>
              {m.map.partial && <p className="small muted mb-2">This document is long, so the map is based on excerpts from start to end.</p>}
              <MindMap map={m.map} onChange={updateMap} onAsk={setAsked} />
            </div>
          ) : m.type === "user" ? (
            <div key={m.id} className="bubble-row rise">
              <IconButton label="Edit and ask again" onClick={() => edit(m.id)}><Pencil size={15} /></IconButton>
              <div className="bubble pre-wrap" data-pin-message={m.logId} data-pin-role="user">{m.text}</div>
            </div>
          ) : (
            <article key={m.id} className="answer-row rise">
              <img src="/favicon.png" alt="Recallo" className="answer-mark" />
              <div className="answer-body">
                <div className="markdown" data-pin-message={m.logId} data-pin-role="ai"><Markdown>{m.text}</Markdown></div>
                {!m.note && <CopyButton text={m.text} />}
              </div>
            </article>
          ))}

          {(loading || uploading) && (
            <div className="answer-row rise" role="status">
              <img src="/favicon.png" alt="" className="answer-mark thinking" />
              <p className="thinking-text">{uploading ? "Reading your document" : mode === "mindmap" ? "Drawing your mind map" : "Recallo is thinking"}<i /><i /><i /></p>
            </div>
          )}
        </div>
      </div>

      <div className="chat-dock">
        <ChatInput
          input={input}
          setInput={setInput}
          onSend={send}
          onStop={() => controller.current?.abort()}
          loading={loading}
          uploading={uploading}
          mode={mode}
          setMode={setMode}
          canSend={canSend}
          canUseDocuments={!!user}
          onFile={upload}
        >
          {mode !== "chat" && documents.length > 0 && (
            <label className="doc-picker small">
              <FileText size={16} className="accent" />
              <span className="visually-hidden">Document</span>
              <select className="form-select form-select-sm" value={fileId} onChange={(e) => setFileId(e.target.value)}>
                <option value="">{mode === "mindmap" ? "No document, only my message" : "All documents (summaries use the newest)"}</option>
                {documents.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
              </select>
            </label>
          )}
        </ChatInput>
        <p className="small muted text-center">Recallo can make mistakes. Check important facts.</p>
        {user && (
          <>
            <SelectionPin />
            <PinsPanel show={showPins} onClose={() => setShowPins(false)} onOpen={openPin} />
          </>
        )}
      </div>
      <NodeChat asked={asked} onClose={() => setAsked(null)} aboveComposer />
    </div>
  );
}
