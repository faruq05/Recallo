import { useCallback } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ArrowLeft, BookX, CalendarClock, FileText, FolderArchive, GalleryHorizontalEnd, Timer, Trash2, TrendingUp } from "lucide-react";
import EditableTitle from "../components/EditableTitle";
import EmptyState from "../components/EmptyState";
import GraphAnalysis from "../components/GraphAnalysis";
import IconButton from "../components/IconButton";
import Loaded from "../components/Loaded";
import { Ring } from "../components/Meter";
import StudyMaterials from "../components/StudyMaterials";
import { read, TOPIC_FIELDS } from "../lib/data";
import { formatScore, formatTime, plural, reviewLabel, toneOf } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";
import { useTopicActions } from "../lib/useTopicActions";

export default function TopicDetail() {
  const { topicId } = useParams();
  const navigate = useNavigate();
  const { rename, archive, remove } = useTopicActions();

  const load = useCallback(async () => {
    const [topic, attempts, reviews] = await Promise.all([
      read(supabase.from("topics").select(`${TOPIC_FIELDS}, archive_status`).eq("topic_id", topicId).maybeSingle()),
      read(supabase.from("quiz_attempts").select("attempt_id, score, submitted_at").eq("topic_id", topicId).order("submitted_at")),
      read(supabase.from("user_topic_review_features").select("next_review_date").eq("topic_id", topicId)),
    ]);
    return { topic, attempts, nextReview: reviews[0]?.next_review_date };
  }, [topicId]);
  const state = useLoad(load);

  return (
    <div className="page">
      <Link to="/topics" className="back-link"><ArrowLeft size={16} /> Back to topics</Link>
      <Loaded state={state} label="Loading topic">
        {({ topic, attempts, nextReview }) => {
          if (!topic) {
            return (
              <EmptyState icon={BookX} title="Topic not found" text="It may have been deleted.">
                <Link to="/topics" className="btn btn-cs">See all topics</Link>
              </EmptyState>
            );
          }
          const latest = attempts.at(-1);
          const review = nextReview && reviewLabel(nextReview);
          return (
            <>
              <header className="page-head">
                <div>
                  <EditableTitle title={topic.title} label="Topic" as="h1"
                    onSave={async (title) => { if (await rename(topic, title)) state.setData((d) => ({ ...d, topic: { ...d.topic, title } })); }} />
                  <p className="row-flex break"><FileText size={16} />{topic.file_name}</p>
                </div>
                <div className="page-actions">
                  {topic.archive_status === "not_archived" && (
                    <IconButton label="Archive topic" onClick={async () => { if (await archive("topic_id", topicId, "Archive this topic?")) navigate("/topics"); }}>
                      <FolderArchive size={19} />
                    </IconButton>
                  )}
                  <IconButton label="Delete topic" className="danger" onClick={async () => { if (await remove(topic)) navigate("/topics"); }}>
                    <Trash2 size={19} />
                  </IconButton>
                  {latest && <Link to={`/flashcards/${latest.attempt_id}`} className="btn btn-ghost"><GalleryHorizontalEnd size={18} /> Flashcards</Link>}
                  <Link to={`/exam?topic=${topicId}`} className="btn btn-cs"><Timer size={18} /> Start 10-question exam</Link>
                </div>
              </header>

              <div className="split">
                <section className="panel rise">
                  <h2 className="panel-title">Topic summary</h2>
                  <p className="reading pre-wrap">{topic.topic_summary || "No summary available."}</p>
                </section>
                <section className="panel hero-glow rise topic-score" style={{ "--i": 1 }}>
                  <Ring value={(latest?.score ?? 0) * 10} size={132} width={11} tone={latest ? toneOf(latest.score) : ""}>
                    <strong className="ring-value num">{latest ? formatScore(latest.score) : "–"}</strong>
                    <span className="small muted">out of 10</span>
                  </Ring>
                  <p>{latest ? `Latest of ${plural(attempts.length, "exam")}` : "Take your first exam to get a score."}</p>
                  {review && <span className={`chip ${review.due ? "bad" : "gold"}`}><CalendarClock size={15} /> Next review: {review.text}</span>}
                </section>
              </div>

              <section className="panel mt-4 rise" style={{ "--i": 2 }}>
                <StudyMaterials topic={topic} />
              </section>

              {attempts.length > 0 && (
                <section className="panel mt-4 rise" style={{ "--i": 2 }}>
                  <h2 className="panel-title row-flex"><TrendingUp size={19} className="accent" /> Your exams</h2>
                  {attempts.length > 1 && <GraphAnalysis history={attempts} />}
                  <ul className="rows">
                    {[...attempts].reverse().map((a) => (
                      <li key={a.attempt_id}>
                        <strong className={`num ${toneOf(a.score) === "gold" ? "accent" : toneOf(a.score)}`}>{formatScore(a.score)}/10</strong>
                        <span className="muted small">{formatTime(a.submitted_at)}</span>
                        <Link to={`/results/${a.attempt_id}`} className="text-link push">See answers</Link>
                      </li>
                    ))}
                  </ul>
                </section>
              )}
            </>
          );
        }}
      </Loaded>
    </div>
  );
}
