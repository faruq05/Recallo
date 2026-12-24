/* eslint-disable react-refresh/only-export-components */
import { createContext, useCallback, useContext, useEffect, useMemo, useState } from "react";
import { Modal } from "react-bootstrap";
import { CircleCheck, TriangleAlert, X } from "lucide-react";
import IconButton from "../components/IconButton";

const FeedbackContext = createContext(null);
let nextId = 1;

function Note({ message, variant, onClose }) {
  useEffect(() => {
    const timer = setTimeout(onClose, variant === "danger" ? 8000 : 4000);
    return () => clearTimeout(timer);
  }, [variant, onClose]);
  const Icon = variant === "success" ? CircleCheck : TriangleAlert;
  return (
    <div className={`toast-note ${variant}`} role={variant === "danger" ? "alert" : "status"}>
      <Icon size={19} />
      <p>{message}</p>
      <IconButton label="Dismiss" onClick={onClose}><X size={16} /></IconButton>
    </div>
  );
}

/** In-page messages and confirmations, in place of browser pop-ups. */
export function FeedbackProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const [question, setQuestion] = useState(null);

  const notify = useCallback((message, variant = "success") => {
    const id = nextId++;
    const close = () => setToasts((list) => list.filter((t) => t.id !== id));
    // Three is as many as anyone reads at once.
    setToasts((list) => [...list.slice(-2), { id, message, variant, close }]);
  }, []);

  const confirm = useCallback(
    (message, action = "Delete") =>
      new Promise((resolve) => setQuestion({ message, action, resolve })),
    [],
  );

  const answer = (value) => {
    question?.resolve(value);
    setQuestion(null);
  };

  const value = useMemo(() => ({ notify, confirm }), [notify, confirm]);

  return (
    <FeedbackContext.Provider value={value}>
      {children}
      <div className="toasts">
        {toasts.map((t) => <Note key={t.id} {...t} onClose={t.close} />)}
      </div>
      <Modal show={!!question} onHide={() => answer(false)} centered size="sm" aria-label="Please confirm">
        <Modal.Body>
          <p className="break">{question?.message}</p>
          <div className="row-flex mt-4" style={{ justifyContent: "flex-end" }}>
            <button type="button" className="btn btn-ghost" onClick={() => answer(false)}>Cancel</button>
            <button type="button" className={`btn ${question?.action === "Delete" ? "btn-danger" : "btn-cs"}`} onClick={() => answer(true)}>
              {question?.action}
            </button>
          </div>
        </Modal.Body>
      </Modal>
    </FeedbackContext.Provider>
  );
}

export const useFeedback = () => useContext(FeedbackContext);
