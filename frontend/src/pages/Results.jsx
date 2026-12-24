import { useCallback, useState } from "react";
import { Link, useLocation, useParams } from "react-router-dom";
import { ArrowLeft, CalendarClock, Check, GalleryHorizontalEnd, RotateCcw, X } from "lucide-react";
import Celebration from "../components/Celebration";
import Loaded from "../components/Loaded";
import { Ring } from "../components/Meter";
import { api } from "../lib/api";
import { read } from "../lib/data";
import { formatScore, formatTime, reviewLabel, toneOf } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";

const verdict = (score) =>
  score === 10 ? ["Perfect score!", "Every answer right. This topic is yours."]
    : score >= 8 ? ["Excellent work!", "You know this topic well. Look over what you missed and keep going."]
      : score >= 6 ? ["Good progress", "You’re close. Review the ones you missed and try again."]
        : ["Keep going", "Now you know exactly what to study. The flashcards below are made from your mistakes."];

export default function Results() {
  const { attemptId } = useParams();
  const { state: opened } = useLocation();
  const [show, setShow] = useState("all");

  const load = useCallback(async () => {
    const [analysis, attempt] = await Promise.all([
      api(`/attempts/${attemptId}/analysis`),
      read(supabase.from("quiz_attempts").select("topic_id, topics(title)").eq("attempt_id", attemptId).maybeSingle()),
    ]);
    const reviews = attempt
      ? await read(supabase.from("user_topic_review_features").select("next_review_date").eq("topic_id", attempt.topic_id)) : [];
    return { ...analysis, topicId: attempt?.topic_id, title: attempt?.topics?.title, nextReview: reviews[0]?.next_review_date };
  }, [attemptId]);
  const state = useLoad(load);

  return (
    <div className="page narrow">
      <Loaded state={state} label="Loading results">
        {({ attempt_data: { score, submitted_at }, questions, topicId, title, nextReview }) => {
          const missed = questions.filter((q) => !q.is_correct).length;
          const [heading, text] = verdict(score);
          const review = nextReview && reviewLabel(nextReview);
          return (
            <>
              {opened?.fresh && score >= 8 && <Celebration />}
              <Link to={topicId ? `/topics/${topicId}` : "/progress"} className="back-link break"><ArrowLeft size={16} /> {title ?? "Progress"}</Link>
              <section className="panel hero-glow result-hero rise">
                <Ring value={score * 10} size={148} width={12} tone={toneOf(score)}>
                  <strong className="ring-value num">{formatScore(score)}</strong>
                  <span className="small muted">out of 10</span>
                </Ring>
                <div className="stack">
                  <div>
                    <h1>{heading}</h1>
                    <p className="muted mt-1">{text}</p>
                  </div>
                  <div className="row-flex wrap">
                    <span className="chip good"><Check size={15} /> {questions.length - missed} correct</span>
                    <span className="chip bad"><X size={15} /> {missed} missed</span>
                    {review && <span className="chip gold"><CalendarClock size={15} /> Next review: {review.text}</span>}
                  </div>
                  <div className="row-flex wrap">
                    <Link to={`/flashcards/${attemptId}`} className="btn btn-cs"><GalleryHorizontalEnd size={18} /> Review flashcards</Link>
                    {topicId && <Link to={`/exam?topic=${topicId}`} className="btn btn-ghost"><RotateCcw size={17} /> New exam</Link>}
                  </div>
                </div>
              </section>

              <div className="group-head">
                <h2>Answer analysis</h2>
                <div className="segmented" role="group" aria-label="Show answers">
                  {[["all", "All"], ["missed", `Missed ${missed}`]].map(([value, label]) => (
                    <button key={value} type="button" className={show === value ? "active" : ""} aria-pressed={show === value} onClick={() => setShow(value)}>{label}</button>
                  ))}
                </div>
              </div>
              <p className="small muted mb-3">Taken {formatTime(submitted_at)}</p>
              {show === "missed" && missed === 0 && <p className="note good">Nothing missed in this exam.</p>}
              <ol className="stack">
                {questions.map((q, i) => (show === "all" || !q.is_correct) && (
                  <li key={q.question_id} className={`panel answer ${q.is_correct ? "right" : "wrong"}`}>
                    <span className={`chip ${q.is_correct ? "good" : "bad"}`}>{q.is_correct ? <Check size={14} /> : <X size={14} />} Question {i + 1} · {q.is_correct ? "Correct" : "Missed"}</span>
                    <h3 className="pre-wrap">{q.question_text}</h3>
                    <p><span className="muted">Your answer:</span>{" "}
                      <strong className={q.is_correct ? "good" : "bad"}>{q.selected_option ? `${q.selected_option}. ${q.selected_option_text}` : "No answer selected"}</strong></p>
                    {!q.is_correct && <p><span className="muted">Correct answer:</span> <strong className="good">{q.correct_option}. {q.correct_option_text}</strong></p>}
                    <p className="explain"><strong>Why:</strong> {q.explanation}</p>
                  </li>
                ))}
              </ol>
            </>
          );
        }}
      </Loaded>
    </div>
  );
}
