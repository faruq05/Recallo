import { useEffect, useState } from "react";
import { Button, Modal } from "react-bootstrap";
import DatePicker from "react-datepicker";
import "react-datepicker/dist/react-datepicker.css";
import { Save, Trash } from "lucide-react";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

/** Edit or delete one to-do. Shown while `task` is set. */
export default function TaskModal({ task, onClose, onChanged }) {
  const { notify, confirm } = useFeedback();
  const [draft, setDraft] = useState(null);

  useEffect(() => {
    if (task) setDraft({ ...task, due_date: new Date(task.due_date) });
  }, [task]);

  const finish = async (query) => {
    try {
      await read(query);
      onClose();
      onChanged();
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const save = () =>
    finish(supabase.from("todos")
      .update({ description: draft.description, due_date: draft.due_date.toISOString() })
      .eq("id", draft.id));

  const remove = async () => {
    if (!(await confirm("Delete this task?"))) return;
    await finish(supabase.from("todos").delete().eq("id", draft.id));
  };

  return (
    <Modal show={!!task} onHide={onClose} centered dialogClassName="modal-dialog modal-dialog-scrollable">
      <Modal.Header closeButton>
        <Modal.Title>{draft?.title}</Modal.Title>
      </Modal.Header>
      <Modal.Body>
        <textarea
          className="form-control mb-3"
          aria-label="Task description"
          rows={10}
          value={draft?.description || ""}
          onChange={(e) => setDraft((old) => ({ ...old, description: e.target.value }))}
        />
        <label>
          <strong>Update Due Date & Time:</strong>
        </label>
        <DatePicker
          selected={draft?.due_date}
          onChange={(date) => date && setDraft((old) => ({ ...old, due_date: date }))}
          className="form-control"
          showTimeSelect
          dateFormat="Pp"
        />
      </Modal.Body>
      <Modal.Footer>
        <Button variant="danger" onClick={remove} aria-label="Delete task">
          <Trash />
        </Button>
        <Button variant="success" onClick={save} aria-label="Save task">
          <Save />
        </Button>
      </Modal.Footer>
    </Modal>
  );
}
