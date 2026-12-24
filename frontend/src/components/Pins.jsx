import { useEffect, useState } from "react";
import { Offcanvas } from "react-bootstrap";
import { Pin, Trash2 } from "lucide-react";
import IconButton from "./IconButton";
import Spinner from "./Spinner";
import { api } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";
import "../pins.css";

const messageOf = (node) => (node?.nodeType === 1 ? node : node?.parentElement)?.closest("[data-pin-message]");

/** A "Pin" button that appears under text selected inside one saved message. */
export function SelectionPin() {
  const { notify } = useFeedback();
  const [target, setTarget] = useState(null);

  useEffect(() => {
    const update = () => {
      const selection = window.getSelection();
      const text = selection?.toString().trim();
      const message = text && messageOf(selection.anchorNode);
      if (!message || messageOf(selection.focusNode) !== message) return setTarget(null);
      const box = selection.getRangeAt(0).getBoundingClientRect();
      setTarget({
        text,
        message_id: message.dataset.pinMessage,
        role: message.dataset.pinRole,
        top: Math.min(box.bottom + 8, window.innerHeight - 48),
        left: Math.min(Math.max(box.left + box.width / 2, 48), window.innerWidth - 48),
      });
    };
    document.addEventListener("selectionchange", update);
    window.addEventListener("scroll", update, true);
    return () => {
      document.removeEventListener("selectionchange", update);
      window.removeEventListener("scroll", update, true);
    };
  }, []);

  const pin = async () => {
    const { message_id, role, text } = target;
    try {
      await api("/pins", { method: "POST", body: { message_id, role, text } });
      window.getSelection().removeAllRanges();
      notify("Pinned.");
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  if (!target) return null;
  return (
    <button type="button" className="btn btn-sm btn-answer selection-pin" style={{ top: target.top, left: target.left }}
      // Pressing the button must not clear the selection first.
      onMouseDown={(e) => e.preventDefault()} onClick={pin}>
      <Pin size={14} /> Pin
    </button>
  );
}

/** Every pin, newest first. Choosing one goes to the message it came from. */
export function PinsPanel({ show, onClose, onOpen }) {
  const { notify } = useFeedback();
  const [pins, setPins] = useState(null);

  useEffect(() => {
    if (!show) return;
    setPins(null);
    api("/pins").then(setPins).catch((error) => {
      setPins([]);
      notify(error.message, "danger");
    });
  }, [show, notify]);

  const remove = async (pin) => {
    try {
      await api(`/pins/${pin.pin_id}`, { method: "DELETE" });
      setPins((list) => list.filter((p) => p.pin_id !== pin.pin_id));
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  return (
    <Offcanvas show={show} onHide={onClose} placement="end" className="pins-panel">
      <Offcanvas.Header closeButton closeVariant="white">
        <Offcanvas.Title>Pins</Offcanvas.Title>
      </Offcanvas.Header>
      <Offcanvas.Body>
        {pins === null ? <Spinner label="Loading pins" /> : pins.length === 0 ? (
          <p className="text-white-50">Nothing pinned yet. Select text in a saved chat and press Pin.</p>
        ) : (
          <ul className="list-unstyled">
            {pins.map((pin) => (
              <li key={pin.pin_id} className="pin-row">
                <button type="button" className="link-btn text-start flex-grow-1" onClick={() => onOpen(pin)}>
                  <span className="pin-text">{pin.text}</span>
                  <small className="d-block text-white-50">
                    {pin.title} · {pin.role === "user" ? "You" : "Recallo"}
                  </small>
                </button>
                <IconButton label="Remove pin" onClick={() => remove(pin)}><Trash2 size={16} /></IconButton>
              </li>
            ))}
          </ul>
        )}
      </Offcanvas.Body>
    </Offcanvas>
  );
}
