import { useState } from "react";
import { Modal } from "react-bootstrap";
import { api } from "../lib/api";
import { ICONS } from "../lib/research";
import { useFeedback } from "../context/FeedbackContext";

const EMPTY = { name: "", subject: "", description: "", field: "", keywords: "", icon: "flask" };

/** Create a research container, or edit one when `container` is given. */
export default function ContainerModal({ container, onClose, onSaved }) {
  const { notify } = useFeedback();
  const [form, setForm] = useState(() => ({ ...EMPTY, ...container }));
  const [busy, setBusy] = useState(false);
  const set = (key) => (e) => setForm((f) => ({ ...f, [key]: e.target.value }));

  const submit = async (e) => {
    e.preventDefault();
    setBusy(true);
    try {
      const saved = await api(container ? `/research/containers/${container.id}` : "/research/containers",
        { method: container ? "PUT" : "POST", body: form });
      onSaved(saved);
    } catch (error) {
      notify(error.message, "danger");
      setBusy(false);
    }
  };

  const field = (key, label, props = {}) => (
    <label className="field">
      <span>{label}</span>
      {props.rows
        ? <textarea className="form-control" value={form[key]} onChange={set(key)} {...props} />
        : <input className="form-control" value={form[key]} onChange={set(key)} {...props} />}
    </label>
  );

  return (
    <Modal show onHide={onClose} centered aria-labelledby="container-title">
      <form onSubmit={submit}>
        <Modal.Header closeButton>
          <Modal.Title id="container-title">{container ? "Edit container" : "Create research container"}</Modal.Title>
        </Modal.Header>
        <Modal.Body>
          <div className="stack">
            {field("name", "Container name", { required: true, maxLength: 120, autoFocus: true, placeholder: "AI-Based Malware Detection" })}
            {field("subject", "Research subject", { required: true, maxLength: 200, placeholder: "Artificial Intelligence and Cybersecurity" })}
            {field("description", "Research description or objective", { required: true, maxLength: 2000, rows: 3 })}
            {field("field", "Research field (optional)", { maxLength: 120 })}
            {field("keywords", "Keywords (optional)", { maxLength: 300 })}
            <fieldset className="field">
              <legend className="small">Icon (optional)</legend>
              <div className="icon-choices">
                {Object.entries(ICONS).map(([name, Icon]) => (
                  <label key={name} title={name}>
                    <input type="radio" name="icon" value={name} checked={form.icon === name} onChange={set("icon")} />
                    <span><Icon size={20} /><span className="visually-hidden">{name}</span></span>
                  </label>
                ))}
              </div>
            </fieldset>
          </div>
        </Modal.Body>
        <Modal.Footer>
          <button type="button" className="btn btn-ghost" onClick={onClose}>Cancel</button>
          <button type="submit" className="btn btn-cs" disabled={busy}>
            {container ? "Save changes" : "Create Container"}
          </button>
        </Modal.Footer>
      </form>
    </Modal>
  );
}
