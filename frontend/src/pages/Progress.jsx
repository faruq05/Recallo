import { useState } from "react";
import { Link } from "react-router-dom";
import { ChevronDown, FileText, TrendingUp } from "lucide-react";
import { Modal } from "react-bootstrap";
import EmptyState from "../components/EmptyState";
import GraphAnalysis from "../components/GraphAnalysis";
import Loaded from "../components/Loaded";
import { Ring } from "../components/Meter";
import { api } from "../lib/api";
import { formatScore, formatTime, plural, toneOf } from "../lib/study";
import { useLoad } from "../lib/useLoad";

async function loadProgress() {
  const { attempts, topics } = await api("/progress");
  const files = {};
  for (const topic of topics) {
    const history = attempts
      .filter((a) => a.topic_id === topic.topic_id)
      .map((a, i, list) => ({ ...a, attempt_number: i + 1, change: i ? formatScore(a.score - list[i - 1].score) : null }));
    if (history.length) (files[topic.file_name] ??= []).push({ ...topic, history });
  }
  return Object.entries(files);
}

const Change = ({ value }) => value !== null && (
  <span className={`small ${value >= 0 ? "good" : "bad"}`}>{value >= 0 ? "+" : ""}{value}</span>
);

function TopicProgress({ topic, onGraph }) {
  const [open, setOpen] = useState(false);
  const latest = topic.history.at(-1);
  return (
    <article className="panel progress-card">
      <div className="row-flex" style={{ gap: "1rem" }}>
        <Ring value={latest.score * 10} tone={toneOf(latest.score)}><strong className="num">{formatScore(latest.score)}</strong></Ring>
        <div className="break">
          <h3><Link to={`/topics/${topic.topic_id}`}>{topic.title}</Link></h3>
          <span className="small muted">{plural(topic.history.length, "exam")} </span><Change value={latest.change} />
        </div>
      </div>
      <button type="button" className="btn btn-sm btn-ghost" onClick={() => onGraph(topic)}><TrendingUp size={16} /> View graph analysis</button>
      <button type="button" className={`accordion-toggle ${open ? "open" : ""}`} aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        Exam marks history <ChevronDown size={17} />
      </button>
      {open && (
        <ul className="rows pop">
          {[...topic.history].reverse().map((a) => (
            <li key={a.attempt_id}>
              <span><strong className="num">Exam {a.attempt_number}: {formatScore(a.score)}/10</strong> <Change value={a.change} /><br /><span className="small muted">{formatTime(a.submitted_at)}</span></span>
              <Link to={`/results/${a.attempt_id}`} className="text-link push small">Answer analysis</Link>
            </li>
          ))}
        </ul>
      )}
    </article>
  );
}

export default function Progress() {
  const state = useLoad(loadProgress);
  const [graph, setGraph] = useState(null);
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Your Progress</h1>
          <p>Every exam you’ve taken, how your marks moved, and what each answer taught you.</p>
        </div>
      </header>
      <Loaded state={state} label="Loading progress">
        {(files) => files.length === 0 ? (
          <EmptyState icon={TrendingUp} title="Nothing to chart yet" text="Take an exam to see your progress here.">
            <Link to="/exam" className="btn btn-cs">Take your first exam</Link>
          </EmptyState>
        ) : files.map(([fileName, topics]) => (
          <section key={fileName}>
            <div className="group-head"><h2><FileText size={20} />{fileName}</h2></div>
            <div className="card-grid" style={{ alignItems: "start" }}>
              {topics.map((topic, i) => (
                <div key={topic.topic_id} className="rise" style={{ "--i": Math.min(i, 8) }}><TopicProgress topic={topic} onGraph={setGraph} /></div>
              ))}
            </div>
          </section>
        ))}
      </Loaded>
      <Modal show={!!graph} onHide={() => setGraph(null)} size="lg" centered aria-labelledby="graph-title">
        <Modal.Header closeButton><Modal.Title id="graph-title">{graph?.title}</Modal.Title></Modal.Header>
        <Modal.Body>{graph && <GraphAnalysis history={graph.history} />}</Modal.Body>
      </Modal>
    </div>
  );
}
