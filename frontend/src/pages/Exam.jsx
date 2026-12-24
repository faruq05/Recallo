import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

const LETTERS = "ABCD";
const clock = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
const storageKey = (examId) => `exam-answers-${examId}`;

export default function Exam() {
  const [params] = useSearchParams();
  const topicId = params.get("topic");
  const navigate = useNavigate();
  const { notify } = useFeedback();

  const [topic, setTopic] = useState(undefined);
  const [exam, setExam] = useState(null);
  const [answers, setAnswers] = useState({});
  const [secondsLeft, setSecondsLeft] = useState(600);
  const [busy, setBusy] = useState(false);
  const deadline = useRef(0);
  const submitted = useRef(false);

  // The server keeps the exam, so a refresh resumes it with the same deadline.
  const begin = useCallback((next) => {
    let saved = {};
    try { saved = JSON.parse(sessionStorage.getItem(storageKey(next.exam_id))) ?? {}; } catch { saved = {}; }
    deadline.current = Date.now() + next.seconds_left * 1000;
    submitted.current = false;
    setAnswers(saved);
    setSecondsLeft(next.seconds_left);
    setExam(next);
  }, []);

  useEffect(() => {
    if (!topicId) return;
    let active = true;
    (async () => {
      try {
        const rows = await read(supabase.from("topics").select("title, file_name").eq("topic_id", topicId));
        if (!active) return;
        setTopic(rows[0] ?? null);
        if (!rows[0]) return;
        const { exam: open } = await api(`/exams/open?topic_id=${topicId}`);
        if (active && open) begin(open);
      } catch (error) {
        if (active) { setTopic(null); notify(error.message, "danger"); }
      }
    })();
    return () => { active = false; };
  }, [topicId, begin, notify]);

  const start = async () => {
    setBusy(true);
    try {
      begin(await api("/exams", { method: "POST", body: { topic_id: topicId } }));
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setBusy(false);
    }
  };

  const submit = useCallback(async () => {
    if (!exam || submitted.current) return;
    submitted.current = true;
    setBusy(true);
    try {
      const result = await api(`/exams/${exam.exam_id}/submit`, { method: "POST", body: { answers } });
      sessionStorage.removeItem(storageKey(exam.exam_id));
      notify(`You scored ${result.score} out of 10.`);
      navigate("/progress");
    } catch (error) {
      notify(error.message, "danger");
      if (error.status === 409 || error.status === 410) {
        setExam(null);
      } else {
        submitted.current = false;
      }
    } finally {
      setBusy(false);
    }
  }, [exam, answers, navigate, notify]);

  const submitRef = useRef(submit);
  useEffect(() => { submitRef.current = submit; }, [submit]);

  useEffect(() => {
    if (!exam) return;
    const tick = () => {
      const left = Math.max(0, Math.round((deadline.current - Date.now()) / 1000));
      setSecondsLeft(left);
      if (left === 0) submitRef.current();
    };
    const timer = setInterval(tick, 500);
    const warn = (e) => { e.preventDefault(); e.returnValue = ""; };
    window.addEventListener("beforeunload", warn);
    return () => { clearInterval(timer); window.removeEventListener("beforeunload", warn); };
  }, [exam]);

  const choose = (questionId, letter) => {
    const next = { ...answers, [questionId]: letter };
    setAnswers(next);
    sessionStorage.setItem(storageKey(exam.exam_id), JSON.stringify(next));
  };

  if (!topicId || topic === null) {
    return (
      <div className="page text-center">
        <h2 className="mb-3">No topic selected</h2>
        <p className="mb-4">Choose a topic on the Topics page, or upload a file to create one.</p>
        <Link to="/topics" className="btn btn-cs">Go to Topics</Link>
      </div>
    );
  }
  if (topic === undefined) return <Spinner />;

  const answered = exam ? exam.questions.filter((q) => answers[q.question_id]).length : 0;

  return (
    <div className="page">
      <h2 className="grad_text text-center">Gear Up! It’s Exam Time!</h2>
      {!exam ? (
        <div className="profile_card exam_rules mx-auto mt-4 text-center">
          <h3 className="mb-2">File: {topic.file_name}</h3>
          <h4 className="mb-2">Topic: {topic.title}</h4>
          <h5 className="mt-4 mb-2 text-start">Exam Rules:</h5>
          <ul className="text-start">
            <li>⏰ Total time: 10 minutes. It keeps running if you leave the page.</li>
            <li>📚 10 multiple choice questions</li>
            <li>✅ Unanswered questions count as wrong when time runs out</li>
          </ul>
          <button type="button" className="btn btn-cs mt-3" onClick={start} disabled={busy}>
            {busy ? "Writing your questions..." : "Start Exam"}
          </button>
        </div>
      ) : (
        <div className="container">
          <div className="d-flex justify-content-between align-items-center my-4 exam_time_header sticky-top">
            <h5 className="exam-timer mb-0" role="timer">{clock(secondsLeft)} left · {answered}/{exam.questions.length} answered</h5>
            <button type="button" className="btn btn-danger" onClick={submit}
              disabled={busy || answered !== exam.questions.length}>
              {busy ? "Submitting..." : "Submit"}
            </button>
          </div>
          <div className="row questions">
            {exam.questions.map((q, i) => (
              <fieldset className="col-lg-6 mb-4 mcq" key={q.question_id}>
                <legend className="fs-6 mb-3 pre-wrap">{i + 1}. {q.question_text}</legend>
                {q.options.map((option, j) => (
                  <label className="form-check d-block" key={LETTERS[j]}>
                    <input className="form-check-input" type="radio" name={q.question_id}
                      checked={answers[q.question_id] === LETTERS[j]} onChange={() => choose(q.question_id, LETTERS[j])} />
                    <span className="form-check-label">{option}</span>
                  </label>
                ))}
              </fieldset>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
