import { useEffect, useState } from "react";
import { Modal } from "react-bootstrap";
import DatePicker from "react-datepicker";
import "react-datepicker/dist/react-datepicker.css";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { LANES } from "../lib/tasks";
import { useFeedback } from "../context/FeedbackContext";

/** Edit or delete one to-do. Shown while `task` is set. */
export default function TaskModal({ task, onClose, onChanged }) {
  const { notify, confirm } = useFeedback();
  const [draft, setDraft] = useState(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    if (task) setDraft({ ...task, description: task.description ?? "", due_date: new Date(task.due_date) });
  }, [task]);

  const finish = async (query) => {
    setSaving(true);
    try {
      await read(query);
      onClose();
      await onChanged();
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setSaving(false);
    }
  };

  const save = (event) => {
    event.preventDefault();
    const { title, description, due_date, status } = draft;
    if (!title.trim() || !due_date) return;
    finish(supabase.from("todos")
      .update({ title: title.trim(), description, due_date: due_date.toISOString(), status })
      .eq("id", draft.id));
  };

  const remove = async () => {
    if (!(await confirm("Delete this task?"))) return;
    await finish(supabase.from("todos").delete().eq("id", draft.id));
  };

  const field = (name) => (value) => setDraft((old) => ({ ...old, [name]: value }));

  return (
    <Modal show={!!task} onHide={onClose} centered aria-labelledby="task-title">
      {draft && (
        <form onSubmit={save}>
          <Modal.Header closeButton><Modal.Title id="task-title">Edit task</Modal.Title></Modal.Header>
          <Modal.Body className="stack">
            <label className="field"><span>Task</span>
              <input className="form-control" maxLength={200} required value={draft.title} onChange={(e) => field("title")(e.target.value)} /></label>
            <label className="field"><span>Details</span>
              <textarea className="form-control" rows={6} value={draft.description} onChange={(e) => field("description")(e.target.value)} /></label>
            <div className="pair">
              <label className="field" htmlFor="edit-due"><span>Due</span>
                <DatePicker id="edit-due" selected={draft.due_date} onChange={field("due_date")} className="form-control" showTimeSelect dateFormat="Pp" autoComplete="off" /></label>
              <label className="field"><span>List</span>
                <select className="form-select" value={draft.status} onChange={(e) => field("status")(e.target.value)}>
                  {LANES.map((lane) => <option key={lane.id} value={lane.id}>{lane.title}</option>)}
                </select></label>
            </div>
          </Modal.Body>
          <Modal.Footer>
            <button type="button" className="btn btn-danger me-auto" onClick={remove} disabled={saving}>Delete</button>
            <button type="button" className="btn btn-ghost" onClick={onClose}>Cancel</button>
            <button type="submit" className="btn btn-cs" disabled={saving}>Save changes</button>
          </Modal.Footer>
        </form>
      )}
    </Modal>
  );
}
