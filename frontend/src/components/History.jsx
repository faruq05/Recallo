import { useEffect, useState } from "react";
import { useMatch, useNavigate } from "react-router-dom";
import { Plus, Pencil, Trash2, X } from "lucide-react";
import IconButton from "./IconButton";
import Spinner from "./Spinner";
import { api } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";

export default function History({ open, onClose, version }) {
  const navigate = useNavigate();
  const current = useMatch("/chat/:conversationId")?.params.conversationId;
  const { notify, confirm } = useFeedback();
  const [conversations, setConversations] = useState(null);
  const [search, setSearch] = useState("");
  const [editing, setEditing] = useState(null);

  useEffect(() => {
    if (!open) return;
    api("/conversations")
      .then(setConversations)
      .catch((error) => {
        setConversations([]);
        notify(error.message, "danger");
      });
  }, [open, version, notify]);

  if (!open) return null;

  const openChat = (id) => {
    navigate(id ? `/chat/${id}` : "/chat");
    if (window.innerWidth < 768) onClose();
  };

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

  const shown = (conversations ?? []).filter((c) => c.title.toLowerCase().includes(search.toLowerCase()));

  return (
    <aside className="history-panel open bg-dark text-white p-3" aria-label="Chat history">
      <div className="d-flex justify-content-between align-items-center mb-3">
        <h5 className="m-0">Chat History</h5>
        <IconButton label="Close history" onClick={onClose}><X size={20} /></IconButton>
      </div>
      <button type="button" className="btn btn-sm btn-answer mb-2 w-100" onClick={() => openChat(null)}>
        <Plus size={16} /> New Chat
      </button>
      <input
        className="form-control form-control-sm bg-dark text-white mb-3"
        placeholder="Search chats"
        aria-label="Search chats"
        value={search}
        onChange={(e) => setSearch(e.target.value)}
      />
      {conversations === null ? (
        <Spinner />
      ) : (
        <ul className="list-group list-group-flush chat-list">
          {shown.length === 0 && <li className="list-group-item bg-dark text-white-50 border-0">No chats found.</li>}
          {shown.map((c) => (
            <li key={c.conversation_id} className={`history_list ${c.conversation_id === current ? "active" : ""}`}>
              <div className="d-flex justify-content-between align-items-center">
                {editing?.id === c.conversation_id ? (
                  <input
                    className="form-control form-control-sm bg-dark text-white"
                    aria-label="Chat title"
                    autoFocus
                    value={editing.title}
                    onChange={(e) => setEditing({ ...editing, title: e.target.value })}
                    onBlur={rename}
                    onKeyDown={(e) => {
                      if (e.key === "Enter") e.target.blur();
                      if (e.key === "Escape") setEditing(null);
                    }}
                  />
                ) : (
                  <button type="button" className="link-btn flex-grow-1 text-start" onClick={() => openChat(c.conversation_id)}>
                    {c.title}
                  </button>
                )}
                <div className="d-flex ms-2">
                  <IconButton label="Rename chat" onClick={() => setEditing({ id: c.conversation_id, title: c.title })}>
                    <Pencil size={16} />
                  </IconButton>
                  <IconButton label="Delete chat" onClick={() => remove(c.conversation_id)}>
                    <Trash2 size={16} />
                  </IconButton>
                </div>
              </div>
            </li>
          ))}
        </ul>
      )}
    </aside>
  );
}
