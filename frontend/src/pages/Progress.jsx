import { useEffect, useState } from "react";
import { ChevronDown, ChevronUp, PackageSearch } from "lucide-react";
import { Modal } from "react-bootstrap";
import { CircularProgressbar, buildStyles } from "react-circular-progressbar";
import "react-circular-progressbar/dist/styles.css";
import GraphAnalysis from "../components/GraphAnalysis";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";

const when = (iso) => new Date(iso).toLocaleString([], { dateStyle: "short", timeStyle: "short" });
const colour = (score) => (score >= 8 ? "#28a745" : score >= 6 ? "#ffc107" : "#dc3545");

function group({ attempts, topics }) {
  const files = {};
  for (const topic of topics) {
    const history = attempts
      .filter((a) => a.topic_id === topic.topic_id)
      .map((a, i, list) => ({ ...a, attempt_number: i + 1, change: i ? +(a.score - list[i - 1].score).toFixed(1) : null }));
    if (history.length) (files[topic.file_name] ??= []).push({ ...topic, history });
  }
  return Object.entries(files);
}

export default function Progress() {
  const { notify } = useFeedback();
  const [files, setFiles] = useState(null);
  const [expanded, setExpanded] = useState({});
  const [graph, setGraph] = useState(null);
  const [analysis, setAnalysis] = useState(null);

  useEffect(() => {
    api("/progress")
      .then((data) => setFiles(group(data)))
      .catch((error) => { setFiles([]); notify(error.message, "danger"); });
  }, [notify]);

  const review = async (attemptId) => {
    setAnalysis({ loading: true });
    try {
      setAnalysis(await api(`/attempts/${attemptId}/analysis`));
    } catch (error) {
      setAnalysis(null);
      notify(error.message, "danger");
    }
  };

  return (
    <div className="page">
      <h2 className="grad_text text-center mb-4">Your Progress Overview</h2>
      <div className="container">
        {files === null ? <Spinner /> : files.length === 0 ? (
          <h5 className="text-warning text-center mt-5">📌 Take exams for progress overview</h5>
        ) : files.map(([fileName, topics]) => (
          <section key={fileName} className="mb-5">
            <h4 className="mb-3 text-break"><PackageSearch className="me-2" /> {fileName}</h4>
            <div className="row g-3">
              {topics.map((topic) => {
                const latest = topic.history[topic.history.length - 1];
                const open = expanded[topic.topic_id];
                return (
                  <div className="col-md-6 col-xl-4" key={topic.topic_id}>
                    <div className="card topic_card text-white h-100">
                      <div className="card-body">
                        <h5 className="card-title mb-1">{topic.title}</h5>
                        <div className="d-flex justify-content-between align-items-center">
                          <div className="my-3" style={{ width: 60 }}>
                            <CircularProgressbar value={latest.score * 10} text={`${+latest.score.toFixed(1)}/10`}
                              styles={buildStyles({ textColor: "white", pathColor: colour(latest.score), trailColor: "#444" })} />
                          </div>
                          <button type="button" className="btn btn-sm btn-answer" onClick={() => setGraph(topic)}>
                            View Graph Analysis
                          </button>
                        </div>
                        <button type="button" aria-expanded={!!open}
                          className="btn btn-sm w-100 d-flex justify-content-between align-items-center text-white ans_drp mt-3"
                          onClick={() => setExpanded((v) => ({ ...v, [topic.topic_id]: !open }))}>
                          Exam Marks History {open ? <ChevronUp size={16} /> : <ChevronDown size={16} />}
                        </button>
                        {open && [...topic.history].reverse().map((a) => (
                          <div key={a.attempt_id} className="marks_hitory mt-2">
                            <div className="d-flex justify-content-between test_details_progress">
                              <strong>Test {a.attempt_number}</strong>
                              <span className="small text-white-50">{when(a.submitted_at)}</span>
                            </div>
                            <div className="d-flex justify-content-between align-items-center mt-2">
                              <span>
                                <strong>{+a.score.toFixed(1)}/10</strong>{" "}
                                {a.change !== null && (
                                  <span className={a.change >= 0 ? "text-success" : "text-danger"}>
                                    ({a.change >= 0 ? "+" : ""}{a.change})
                                  </span>
                                )}
                              </span>
                              <button type="button" className="btn btn-sm btn-answer" onClick={() => review(a.attempt_id)}>
                                Answer Analysis
                              </button>
                            </div>
                          </div>
                        ))}
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>
        ))}
      </div>

      <Modal show={!!graph} onHide={() => setGraph(null)} size="lg" centered contentClassName="bg-dark text-white">
        <Modal.Header closeButton closeVariant="white"><Modal.Title>Graph Analysis: {graph?.title}</Modal.Title></Modal.Header>
        <Modal.Body className="pt-5">{graph && <GraphAnalysis history={graph.history} />}</Modal.Body>
      </Modal>

      <Modal show={!!analysis} onHide={() => setAnalysis(null)} size="xl" scrollable contentClassName="bg-dark text-white">
        <Modal.Header closeButton closeVariant="white">
          <div>
            <Modal.Title>Answer Analysis</Modal.Title>
            {analysis?.attempt_data && (
              <span className="small">Score: {analysis.attempt_data.score}/10 · {when(analysis.attempt_data.submitted_at)}</span>
            )}
          </div>
        </Modal.Header>
        <Modal.Body>
          {analysis?.loading ? <Spinner /> : analysis?.questions.map((q, i) => (
            <div key={q.question_id} className="dedicated_answer_box">
              <p className="pre-wrap"><strong>Q{i + 1}:</strong> {q.question_text}</p>
              <p>
                <strong>Your answer:</strong>{" "}
                <span className={q.is_correct ? "text-success" : "text-danger"}>
                  {q.selected_option ? `(${q.selected_option}) ${q.selected_option_text}` : "No answer selected"}
                </span>
              </p>
              {!q.is_correct && (
                <p><strong>Correct answer:</strong> <span className="text-success">({q.correct_option}) {q.correct_option_text}</span></p>
              )}
              <p className="expl"><strong>Explanation:</strong> {q.explanation}</p>
            </div>
          ))}
        </Modal.Body>
      </Modal>
    </div>
  );
}
