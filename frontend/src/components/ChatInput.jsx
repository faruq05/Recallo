import TextareaAutosize from "react-textarea-autosize";
import { Ban, MoveUpRight } from "lucide-react";
import FileUpload from "./FileUpload";

const MODES = [["chat", "Chat"], ["document", "Doc"], ["mindmap", "Mind Map"]];

export default function ChatInput({
  input, setInput, onSend, onStop, loading, uploading, mode, setMode, canSend, canUseDocuments, onFile,
}) {
  return (
    <div className="chat-input-section">
      <div className="chat-textarea-wrapper">
        <TextareaAutosize
          rows={1}
          maxRows={8}
          maxLength={mode === "mindmap" ? 2000 : 8000}
          aria-label="Your message"
          placeholder={mode === "mindmap" ? "What do you want to study, and how much time do you have?" : "What would you like to ask me today?😄"}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
              e.preventDefault();
              onSend();
            }
          }}
          className="chat-textarea"
        />
      </div>
      <div className="chat-actions">
        <div className="fl_action d-flex align-items-center">
          {canUseDocuments && (
            <>
              <FileUpload onFile={onFile} disabled={uploading} />
              <div className="mode-toggle ms-2" role="radiogroup" aria-label="Chat mode">
                {MODES.map(([value, label]) => (
                  <label key={value} className={mode === value ? "active" : ""}>
                    <input type="radio" name="chat-mode" className="visually-hidden" value={value}
                      checked={mode === value} disabled={loading} onChange={() => setMode(value)} />
                    {label}
                  </label>
                ))}
              </div>
            </>
          )}
        </div>
        <div className="msg_send d-flex">
          {loading && (
            <button type="button" className="btn btn-otl stop_btn" onClick={onStop} aria-label="Stop">
              <Ban color="#ffffff" />
            </button>
          )}
          <button type="button" className="send-button btn btn-cs btn-otl" onClick={onSend} disabled={loading || !canSend} aria-label="Send">
            <MoveUpRight />
          </button>
        </div>
      </div>
    </div>
  );
}
