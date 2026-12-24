import { useId } from "react";
import { FontAwesomeIcon } from "@fortawesome/react-fontawesome";
import { faPlus } from "@fortawesome/free-solid-svg-icons";
import { MAX_UPLOAD_BYTES } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";

export default function FileUpload({ onFile, disabled }) {
  const id = useId();
  const { notify } = useFeedback();

  const change = (event) => {
    const file = event.target.files[0];
    event.target.value = ""; // allow choosing the same file again
    if (!file) return;
    if (!file.name.toLowerCase().endsWith(".pdf")) notify("Only PDF files are supported.", "danger");
    else if (file.size > MAX_UPLOAD_BYTES) notify("That file is larger than 5 MB.", "danger");
    else onFile(file);
  };

  return (
    <>
      <input type="file" id={id} className="visually-hidden file-input" accept=".pdf,application/pdf" onChange={change} disabled={disabled} />
      <label htmlFor={id} className="upload-icon chat_ic" title="Upload a PDF (up to 5 MB)">
        <FontAwesomeIcon icon={faPlus} style={{ color: "#ffffff", cursor: "pointer" }} />
        <span className="visually-hidden">Upload a PDF</span>
      </label>
    </>
  );
}
