import { useCallback, useEffect, useState } from "react";
import { Link, useMatch, useNavigate } from "react-router-dom";
import { Pencil, Search, Trash2 } from "lucide-react";
import IconButton from "./IconButton";
import { api } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";

/** Saved chats: open, search, rename and delete. */
export default function History({ version, onOpen }) {
  const navigate = useNavigate();
  const current = useMatch("/chat/:conversationId")?.params.conversationId;
  const { notify, confirm } = useFeedback();
  const [conversations, setConversations] = useState(null);
  const [failed, setFailed] = useState(false);
  const [search, setSearch] = useState(null);
  const [editing, setEditing] = useState(null);

  const load = useCallback(() => {
    setFailed(false);
    api("/conversations").then(setConversations).catch(() => setFailed(true));
  }, []);
  useEffect(load, [load, version]);

  const rename = async () => {
    const { id, title } = editing;
    setEditing(null);
    if (!title.trim()) return;
    try {
      await api(`/conversations/${id}`, { method: "PUT", body: { title } });
      setConversations((list) => list.map((c) => (c.conversation_id === id ? { ...c, title } : c)));
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const remove = async (id) => {
    if (!(await confirm("Delete this conversation?"))) return;
    try {
      await api(`/conversations/${id}`, { method: "DELETE" });
      setConversations((list) => list.filter((c) => c.conversation_id !== id));
      if (id === current) navigate("/chat");
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const shown = (conversations ?? []).filter((c) => c.title.toLowerCase().includes((search ?? "").toLowerCase()));

  return (
    <section className="chats" aria-label="Chat history">
      <div className="chats-head">
        <span>Recent chats</span>
        <IconButton label={search === null ? "Search chats" : "Close search"} aria-expanded={search !== null}
          onClick={() => setSearch(search === null ? "" : null)}>
          <Search size={15} />
        </IconButton>
      </div>
      {search !== null && (
        <input className="form-control form-control-sm" placeholder="Search chats" aria-label="Search chats" autoFocus
          value={search} onChange={(e) => setSearch(e.target.value)} />
      )}
      {failed ? (
        <button type="button" className="text-link small px-3" onClick={load}>Couldn’t load chats. Try again</button>
      ) : conversations === null ? (
        <div className="stack px-2" style={{ gap: ".5rem" }} role="status" aria-label="Loading chats">
          {[1, 2, 3].map((n) => <div key={n} className="skeleton" style={{ height: 28 }} />)}
        </div>
      ) : (
        <ul>
          {shown.length === 0 && <li className="small muted px-3">{search ? "No chats match." : "Your chats will show up here."}</li>}
          {shown.map((c) => (
            <li key={c.conversation_id} className={`chat-row ${c.conversation_id === current ? "active" : ""}`}>
              {editing?.id === c.conversation_id ? (
                <input className="form-control form-control-sm m-0" aria-label="Chat title" maxLength={120} autoFocus
                  value={editing.title}
                  onChange={(e) => setEditing({ ...editing, title: e.target.value })}
                  onBlur={rename}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") e.target.blur();
                    if (e.key === "Escape") setEditing(null);
                  }} />
              ) : (
                <>
                  <Link to={`/chat/${c.conversation_id}`} className="title" title={c.title} onClick={onOpen}>{c.title}</Link>
                  <span className="tools">
                    <IconButton label="Rename chat" onClick={() => setEditing({ id: c.conversation_id, title: c.title })}><Pencil size={14} /></IconButton>
                    <IconButton label="Delete chat" className="danger" onClick={() => remove(c.conversation_id)}><Trash2 size={14} /></IconButton>
                  </span>
                </>
              )}
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
