import { useEffect, useRef, useState } from "react";
import { Link, useLocation, useNavigate, useOutletContext, useParams } from "react-router-dom";
import ReactMarkdown from "react-markdown";
import { Pencil, Pin } from "lucide-react";
import aivis from "../assets/ai-assistant.png";
import ChatInput from "../components/ChatInput";
import IconButton from "../components/IconButton";
import MindMap from "../components/MindMap";
import { PinsPanel, SelectionPin } from "../components/Pins";
import { findRange } from "../lib/highlight";
import RecalloVisual3D from "../components/RecalloVisual3D";
import { api, uploadPdf } from "../lib/api";
import { useAuth } from "../context/AuthContext";
import { useFeedback } from "../context/FeedbackContext";

let nextId = 1;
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
  const [mode, setMode] = useState(opened?.mode ?? "chat");
  const [documents, setDocuments] = useState([]);
  const [fileId, setFileId] = useState("");
  const [showPins, setShowPins] = useState(false);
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
    if (!conversationId || !user) return;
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
      });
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
    const bubble = found.closest(".chat-response");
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

  const askAbout = (question) => {
    setMode("chat");
    setInput(question);
  };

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

  const name = user?.user_metadata?.full_name;

  return (
    <div className="chat-page">
      <div className="chatinterface">
        {user && (
          <button type="button" className="btn btn-sm btn-outline-light pins-button" onClick={() => setShowPins(true)}>
            <Pin size={14} /> Pins
          </button>
        )}
        <div className="chat-response-section" ref={scroller}>
          <div className="chat-header text-center mb-4">
            <RecalloVisual3D />
            <h2 className="grad_text mt-2">Hello{name ? `, ${name}` : ""}! Ask Recallo</h2>
            {!user && <p className="text-white-50">You can chat without an account. Sign in to save chats and study your documents.</p>}
          </div>

          {messages.map((m) => m.type === "map" ? (
            <div key={m.id} className="chat-map fade-in-down">
              <div className="d-flex flex-wrap justify-content-between gap-2 mb-2">
                <strong>Your mind map is ready and saved in Mind Maps.</strong>
                <Link to={`/mindmaps/${m.map.map_id}`} className="text-warning">Open full page</Link>
              </div>
              {m.map.partial && <p className="small text-white-50 mb-2">This document is long, so the map is based on excerpts from start to end.</p>}
              <MindMap map={m.map} onChange={updateMap} onAsk={askAbout} />
            </div>
          ) : (
            <div key={m.id} className={`chat-response ${m.type}`}>
              {m.type === "user" ? (
                <>
                  <p className="mb-0 pre-wrap">
                    <strong className="d-block mb-2">You:</strong>
                    <span data-pin-message={m.logId} data-pin-role="user">{m.text}</span>
                  </p>
                  <div className="message-actions d-flex mt-2">
                    <IconButton label="Edit and ask again" className="chat_ic" onClick={() => edit(m.id)}>
                      <Pencil size={16} />
                    </IconButton>
                  </div>
                </>
              ) : (
                <div className="fade-in-down">
                  <strong className="d-flex align-items-center mb-3 ai_response">
                    <img src={aivis} alt="" className="img-fluid visual_img rec_img" />
                    Recallo:
                  </strong>
                  <div data-pin-message={m.logId} data-pin-role="ai">
                    <ReactMarkdown>{m.text}</ReactMarkdown>
                  </div>
                </div>
              )}
            </div>
          ))}
          {(loading || uploading) && (
            <div className="chat-response ai" role="status">
              <span className="spinner-border spinner-border-sm me-2" />
              {uploading ? "Reading your document..." : mode === "mindmap" ? "Drawing your mind map..." : "Recallo is thinking..."}
            </div>
          )}
        </div>

        {mode !== "chat" && documents.length > 0 && (
          <label className="doc-picker small">
            <span className="me-2">Document</span>
            <select className="form-select form-select-sm" value={fileId} onChange={(e) => setFileId(e.target.value)}>
              <option value="">{mode === "mindmap" ? "No document, only my message" : "All documents (summaries use the newest)"}</option>
              {documents.map((d) => <option key={d.id} value={d.id}>{d.name}</option>)}
            </select>
          </label>
        )}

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
        />
        {user && (
          <>
            <SelectionPin />
            <PinsPanel show={showPins} onClose={() => setShowPins(false)} onOpen={openPin} />
          </>
        )}
      </div>
    </div>
  );
}
