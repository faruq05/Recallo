import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useNavigate, useSearchParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, BookOpen, BookX, CircleCheckBig, Clock, ListChecks, Search, Send, Timer, X } from "lucide-react";
import EmptyState from "../components/EmptyState";
import Loaded from "../components/Loaded";
import { Meter, Ring } from "../components/Meter";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { read, topicsQuery } from "../lib/data";
import { useLoad } from "../lib/useLoad";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

const LETTERS = "ABCD";
const LEVELS = [
  ["easy", "Easy", "Key facts and definitions from your notes."],
  ["medium", "Medium", "Understanding and applying the ideas."],
  ["hard", "Hard", "Analysis, tricky cases and combined ideas."],
];
const levelName = (value) => LEVELS.find(([level]) => level === value)?.[1];
const clock = (s) => `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
const storageKey = (examId) => `exam-answers-${examId}`;
const loadChoices = () => read(topicsQuery("not_archived"));

/** The Exams page before a topic is chosen. */
function ChooseTopic() {
  const state = useLoad(loadChoices);
  const [search, setSearch] = useState("");
  return (
    <div className="page narrow">
      <header className="page-head">
        <div>
          <h1>Ready for an exam?</h1>
          <p>Choose a topic. You get 10 questions and 10 minutes.</p>
        </div>
        {state.data?.length > 0 && (
          <label className="search">
            <Search size={17} />
            <input type="search" className="form-control" placeholder="Search topics" aria-label="Search topics" value={search} onChange={(e) => setSearch(e.target.value)} />
          </label>
        )}
      </header>
      <Loaded state={state} label="Loading topics">
        {(topics) => {
          const shown = topics.filter((t) => `${t.title} ${t.file_name}`.toLowerCase().includes(search.toLowerCase()));
          if (!topics.length) {
            return (
              <EmptyState icon={BookOpen} title="No topics to test yet" text="Upload a PDF and Recallo turns it into topics with exams.">
                <Link to="/topics" className="btn btn-cs">Upload a PDF</Link>
              </EmptyState>
            );
          }
          return (
            <ul className="pick-list">
              {shown.length === 0 && <li className="muted">No topics match.</li>}
              {shown.map((t, i) => (
                <li key={t.topic_id} className="rise" style={{ "--i": Math.min(i, 10) }}>
                  <Link to={`/exam?topic=${t.topic_id}`} className="panel lift pick">
                    <span className="icon-tile"><Timer size={21} /></span>
                    <span className="break"><strong>{t.title}</strong><span className="small muted">{t.file_name}</span></span>
                    <span className={`chip push ${t.topic_status === "Weak" ? "bad" : t.topic_status === "Completed" ? "good" : ""}`}>{t.topic_status}</span>
                    <ArrowRight size={18} className="accent" />
                  </Link>
                </li>
              ))}
            </ul>
          );
        }}
      </Loaded>
    </div>
  );
}

export default function Exam() {
  const [params] = useSearchParams();
  const topicId = params.get("topic");
  const navigate = useNavigate();
  const { notify, confirm } = useFeedback();

  const [topic, setTopic] = useState(undefined);
  const [exam, setExam] = useState(null);
  const [answers, setAnswers] = useState({});
  const [secondsLeft, setSecondsLeft] = useState(600);
  const [busy, setBusy] = useState(false);
  const [position, setPosition] = useState(0);
  const [level, setLevel] = useState("medium");
  const deadline = useRef(0);
  const submitted = useRef(false);

  // The server keeps the exam, so a refresh resumes it with the same deadline.
  const begin = useCallback((next) => {
    let saved = {};
    try { saved = JSON.parse(sessionStorage.getItem(storageKey(next.exam_id))) ?? {}; } catch { saved = {}; }
    deadline.current = Date.now() + next.seconds_left * 1000;
    submitted.current = false;
    setAnswers(saved);
    // Carry on at the first question without an answer.
    setPosition(Math.max(0, next.questions.findIndex((q) => !saved[q.question_id])));
    setSecondsLeft(next.seconds_left);
    setExam(next);
  }, []);

  useEffect(() => {
    setTopic(undefined);
    setExam(null);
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
      begin(await api("/exams", { method: "POST", body: { topic_id: topicId, difficulty: level } }));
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
      navigate(`/results/${result.attempt_id}`, { replace: true, state: { fresh: true } });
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

  // A to D, or 1 to 4, choose an answer.
  const chooseRef = useRef(choose);
  useEffect(() => { chooseRef.current = choose; });
  useEffect(() => {
    if (!exam || busy) return;
    const press = (e) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const at = Math.max(LETTERS.indexOf(e.key.toUpperCase()), "1234".indexOf(e.key));
      if (at >= 0) chooseRef.current(exam.questions[position].question_id, LETTERS[at]);
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, [exam, busy, position]);

  const leave = async () => {
    if (await confirm("Leave this exam? Your answers are kept, but the clock keeps running.", "Leave")) navigate("/exam");
  };

  if (!topicId) return <ChooseTopic />;
  if (topic === null) {
    return (
      <EmptyState icon={BookX} title="Topic not found" text="Choose another topic, or upload a file to create one.">
        <Link to="/exam" className="btn btn-cs">Choose a topic</Link>
      </EmptyState>
    );
  }
  if (topic === undefined) return <Spinner label="Getting your exam ready" />;

  if (!exam) {
    const rules = [
      [Clock, "10 minutes", "The clock keeps running if you leave the page."],
      [ListChecks, "10 questions", "One at a time. You can go back and change an answer."],
      [CircleCheckBig, "Answer everything", "Unanswered questions count as wrong when time runs out."],
    ];
    return (
      <div className="page narrow">
        <Link to={`/topics/${topicId}`} className="back-link"><ArrowLeft size={16} /> Back to topic</Link>
        <section className="panel hero-glow exam-intro rise">
          <span className="chip gold break">{topic.file_name}</span>
          <h1>{topic.title}</h1>
          <ul>
            {rules.map(([Icon, title, text]) => (
              <li key={title}><span className="icon-tile"><Icon size={21} /></span><span><strong>{title}</strong><span className="muted">{text}</span></span></li>
            ))}
          </ul>
          <div className="exam-level">
            <strong id="exam-level">Difficulty</strong>
            <div className="segmented" role="group" aria-labelledby="exam-level">
              {LEVELS.map(([value, label]) => (
                <button key={value} type="button" className={level === value ? "active" : ""} aria-pressed={level === value} disabled={busy} onClick={() => setLevel(value)}>{label}</button>
              ))}
            </div>
            <span className="small muted">{LEVELS.find(([value]) => value === level)[2]}</span>
          </div>
          <button type="button" className="btn btn-cs btn-lg" onClick={start} disabled={busy}>
            {busy ? "Writing your questions…" : <>Start exam <ArrowRight size={19} /></>}
          </button>
          {busy && <div className="busy-bar" role="status" aria-label="Writing your questions" />}
        </section>
      </div>
    );
  }

  const total = exam.questions.length;
  const answered = exam.questions.filter((q) => answers[q.question_id]).length;
  const question = exam.questions[position];
  const last = position === total - 1;
  const firstOpen = exam.questions.findIndex((q) => !answers[q.question_id]);
  const urgent = secondsLeft <= 60;

  return (
    <div className="exam-stage">
      <header className="exam-top">
        <button type="button" className="btn btn-sm btn-ghost" onClick={leave}><X size={17} /> <span>Leave</span></button>
        <strong className="exam-topic">{topic.title}</strong>
        <div className={`exam-clock ${urgent ? "urgent" : ""}`} role="timer" aria-label={`${clock(secondsLeft)} left`}>
          <Ring value={(secondsLeft / 600) * 100} size={30} width={4} tone={urgent ? "bad" : ""} />
          <span className="num">{clock(secondsLeft)}</span>
        </div>
      </header>

      <div className="exam-body">
        <div className="exam-column">
          <div className="row-flex between small">
            <strong>Question {position + 1} of {total} · {levelName(exam.difficulty)}</strong>
            <span className="muted">{answered} answered</span>
          </div>
          <Meter value={(answered / total) * 100} label="Questions answered" />
          <nav className="exam-dots" aria-label="Questions">
            {exam.questions.map((q, i) => (
              <button key={q.question_id} type="button" className={`${i === position ? "current" : ""} ${answers[q.question_id] ? "done" : ""}`}
                aria-current={i === position ? "step" : undefined} aria-label={`Question ${i + 1}${answers[q.question_id] ? ", answered" : ""}`} onClick={() => setPosition(i)}>{i + 1}</button>
            ))}
          </nav>

          <fieldset className="panel question rise" key={question.question_id} disabled={busy}>
            <legend className="pre-wrap">{question.question_text}</legend>
            {question.options.map((option, i) => (
              <label key={LETTERS[i]} className={`option ${answers[question.question_id] === LETTERS[i] ? "chosen" : ""}`}>
                <input type="radio" className="visually-hidden" name={question.question_id} checked={answers[question.question_id] === LETTERS[i]}
                  onChange={() => choose(question.question_id, LETTERS[i])} />
                <span className="letter" aria-hidden="true">{LETTERS[i]}</span>
                <span className="break">{option}</span>
              </label>
            ))}
          </fieldset>
          <p className="keys-hint small muted">Tip: press A, B, C or D to answer.</p>
        </div>
      </div>

      <footer className="exam-foot">
        <button type="button" className="btn btn-ghost" disabled={position === 0 || busy} onClick={() => setPosition(position - 1)}><ArrowLeft size={18} /> Previous</button>
        {answered === total ? (
          <button type="button" className="btn btn-cs" onClick={submit} disabled={busy}>{busy ? "Marking…" : <>Submit exam <Send size={17} /></>}</button>
        ) : last ? (
          <button type="button" className="btn btn-ghost" onClick={() => setPosition(firstOpen)}>{total - answered} left to answer</button>
        ) : (
          <button type="button" className="btn btn-cs" onClick={() => setPosition(position + 1)}>Next <ArrowRight size={18} /></button>
        )}
        {answered === total && !last && (
          <button type="button" className="btn btn-ghost" onClick={() => setPosition(position + 1)} disabled={busy}>Next</button>
        )}
      </footer>
    </div>
  );
}
