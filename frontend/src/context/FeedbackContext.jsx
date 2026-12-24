/* eslint-disable react-refresh/only-export-components */
import { createContext, useCallback, useContext, useMemo, useState } from "react";
import { Modal, Button, Toast, ToastContainer } from "react-bootstrap";

const FeedbackContext = createContext(null);
let nextId = 1;

/** In-page messages and confirmations, in place of browser pop-ups. */
export function FeedbackProvider({ children }) {
  const [toasts, setToasts] = useState([]);
  const [question, setQuestion] = useState(null);

  const notify = useCallback((message, variant = "success") => {
    setToasts((list) => [...list, { id: nextId++, message, variant }]);
  }, []);

  const confirm = useCallback(
    (message, action = "Delete") =>
      new Promise((resolve) => setQuestion({ message, action, resolve })),
    [],
  );

  const answer = (value) => {
    question.resolve(value);
    setQuestion(null);
  };

  const value = useMemo(() => ({ notify, confirm }), [notify, confirm]);

  return (
    <FeedbackContext.Provider value={value}>
      {children}
      <ToastContainer position="top-center" className="p-3 position-fixed" style={{ zIndex: 2000 }}>
        {toasts.map((t) => (
          <Toast
            key={t.id}
            bg={t.variant}
            autohide
            delay={t.variant === "danger" ? 8000 : 4000}
            onClose={() => setToasts((list) => list.filter((x) => x.id !== t.id))}
          >
            <Toast.Header closeLabel="Dismiss">
              <strong className="me-auto">Recallo</strong>
            </Toast.Header>
            <Toast.Body className="text-white" role="status">{t.message}</Toast.Body>
          </Toast>
        ))}
      </ToastContainer>
      <Modal show={!!question} onHide={() => answer(false)} centered contentClassName="bg-dark text-white">
        <Modal.Body>{question?.message}</Modal.Body>
        <Modal.Footer>
          <Button variant="secondary" onClick={() => answer(false)}>Cancel</Button>
          <Button variant="danger" onClick={() => answer(true)}>{question?.action}</Button>
        </Modal.Footer>
      </Modal>
    </FeedbackContext.Provider>
  );
}

export const useFeedback = () => useContext(FeedbackContext);
