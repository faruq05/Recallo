import TextareaAutosize from "react-textarea-autosize";
import { ArrowUp, FileText, MessageCircle, Network, Square } from "lucide-react";
import FileUpload from "./FileUpload";

const MODES = [
  ["chat", "Chat", MessageCircle, "Ask Recallo anything"],
  ["document", "Doc", FileText, "Ask about your documents"],
  ["mindmap", "Mind Map", Network, "What do you want to study, and how much time do you have?"],
];

export default function ChatInput({
  input, setInput, onSend, onStop, loading, uploading, mode, setMode, canSend, canUseDocuments, onFile, children,
}) {
  return (
    <div className="composer">
      {children}
      <TextareaAutosize
        minRows={1}
        maxRows={8}
        maxLength={mode === "mindmap" ? 2000 : 8000}
        aria-label="Your message"
        placeholder={MODES.find(([value]) => value === mode)[3]}
        value={input}
        onChange={(e) => setInput(e.target.value)}
        onKeyDown={(e) => {
          if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
            e.preventDefault();
            onSend();
          }
        }}
      />
      <div className="composer-bar">
        {canUseDocuments && (
          <>
            <FileUpload onFile={onFile} disabled={uploading} />
            <div className="segmented" role="radiogroup" aria-label="Chat mode">
              {MODES.map(([value, label, Icon]) => (
                <label key={value} className={mode === value ? "active" : ""}>
                  <input type="radio" name="chat-mode" className="visually-hidden" value={value}
                    checked={mode === value} disabled={loading} onChange={() => setMode(value)} />
                  <Icon size={15} /><span>{label}</span>
                </label>
              ))}
            </div>
          </>
        )}
        {loading ? (
          <button type="button" className="send stop" onClick={onStop} aria-label="Stop" title="Stop"><Square size={15} fill="currentColor" /></button>
        ) : (
          <button type="button" className="send" onClick={onSend} disabled={!canSend} aria-label="Send" title="Send"
            // On phones, leaving the message box brings the tab bar back, which moves this button mid-tap.
            onMouseDown={(e) => e.preventDefault()}><ArrowUp size={20} /></button>
        )}
      </div>
    </div>
  );
}
