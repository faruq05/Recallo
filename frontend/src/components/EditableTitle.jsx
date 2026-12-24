import { useState } from "react";
import { Pencil } from "lucide-react";
import IconButton from "./IconButton";

/** A heading with a pencil that turns it into a text box. `onSave` gets the trimmed new title. */
export default function EditableTitle({ title, label, onSave, as: Heading = "h3", children }) {
  const [draft, setDraft] = useState(null);

  const save = () => {
    const next = draft?.trim();
    setDraft(null);
    if (next && next !== title) onSave(next);
  };

  if (draft !== null) {
    return (
      <input className="form-control" aria-label={`${label} title`} maxLength={200} autoFocus value={draft}
        onChange={(e) => setDraft(e.target.value)}
        onBlur={save}
        onKeyDown={(e) => {
          if (e.key === "Enter") e.target.blur();
          if (e.key === "Escape") setDraft(null);
        }} />
    );
  }
  return (
    <div className="editable-title">
      <Heading className="break">{children ?? title}</Heading>
      <IconButton label={`Rename ${label.toLowerCase()}`} onClick={() => setDraft(title)}><Pencil size={16} /></IconButton>
    </div>
  );
}
