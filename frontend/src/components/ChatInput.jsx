import TextareaAutosize from "react-textarea-autosize";
import { Ban, MoveUpRight } from "lucide-react";
import FileUpload from "./FileUpload";

export default function ChatInput({
  input, setInput, onSend, onStop, loading, uploading, documentMode, setDocumentMode, canUseDocuments, onFile,
}) {
  return (
    <div className="chat-input-section">
      <div className="chat-textarea-wrapper">
        <TextareaAutosize
          rows={1}
          maxRows={8}
          maxLength={8000}
          aria-label="Your message"
          placeholder="What would you like to ask me today?😄"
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
              <div className="mode-toggle ms-2">
                <input
                  type="checkbox"
                  id="modeSwitch"
                  aria-label="Document mode"
                  checked={documentMode}
                  onChange={() => setDocumentMode(!documentMode)}
                />
                <label htmlFor="modeSwitch" className="toggle-label">
                  <span className="toggle-left">Chat</span>
                  <span className="toggle-right">Doc</span>
                  <span className="toggle-ball"></span>
                </label>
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
          <button type="button" className="send-button btn btn-cs btn-otl" onClick={onSend} disabled={loading || !input.trim()} aria-label="Send">
            <MoveUpRight />
          </button>
        </div>
      </div>
    </div>
  );
}
