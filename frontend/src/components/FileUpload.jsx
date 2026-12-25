import { useId, useState } from "react";
import { FileUp, Paperclip } from "lucide-react";
import { MAX_UPLOAD_BYTES, UPLOAD_TYPES } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";

/** Choose a PDF, Word, text or Markdown file. `large` gives a drop area; otherwise it is a small attach button. */
export default function FileUpload({ onFile, disabled, large = false }) {
  const id = useId();
  const { notify } = useFeedback();
  const [over, setOver] = useState(false);

  const accept = (file) => {
    if (!file) return;
    if (!UPLOAD_TYPES.some((ext) => file.name.toLowerCase().endsWith(ext))) notify("Only PDF, Word, text and Markdown files are supported.", "danger");
    else if (file.size > MAX_UPLOAD_BYTES) notify("That file is larger than 5 MB.", "danger");
    else onFile(file);
  };

  const change = (event) => {
    const file = event.target.files[0];
    event.target.value = ""; // allow choosing the same file again
    accept(file);
  };

  const input = <input type="file" id={id} className="visually-hidden file-input" accept={UPLOAD_TYPES.join(",")} onChange={change} disabled={disabled} />;

  if (!large) {
    return (
      <>
        {input}
        <label htmlFor={id} className="attach" title="Upload a file (up to 5 MB)">
          <Paperclip size={17} /><span>Attach file</span>
        </label>
      </>
    );
  }
  return (
    <>
      {input}
      <label
        htmlFor={id}
        className={`dropzone ${over ? "over" : ""}`}
        onDragOver={(e) => { e.preventDefault(); setOver(true); }}
        onDragLeave={() => setOver(false)}
        onDrop={(e) => { e.preventDefault(); setOver(false); if (!disabled) accept(e.dataTransfer.files[0]); }}
      >
        <span className="icon-tile big"><FileUp size={32} strokeWidth={1.7} /></span>
        <strong>{over ? "Drop it here" : "Drag and drop a file"}</strong>
        <span className="muted">PDF, Word, text or Markdown, up to 5 MB. Recallo finds the topics and prepares your exams.</span>
        <span className="btn btn-cs">Browse files</span>
      </label>
    </>
  );
}
