import { useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { BarChart2, Clock, Eye, PackageSearch, TrendingDown, TrendingUp } from "lucide-react";
import { Modal, ProgressBar } from "react-bootstrap";
import FlashcardCarousel from "../components/FlashcardCarousel";
import RadarGraph from "../components/RadarGraph";
import Spinner from "../components/Spinner";
import TopicCard from "../components/TopicCard";
import { api } from "../lib/api";
import { byFile, read, topicsQuery } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

const day = (value) => new Date(value).toLocaleDateString("en-GB");

export default function StudyMetrics() {
  const navigate = useNavigate();
  const { notify } = useFeedback();
  const [data, setData] = useState(null);
  const [graph, setGraph] = useState(null);
  const [cards, setCards] = useState(null);

  useEffect(() => {
    (async () => {
      try {
        await api("/reviews/refresh", { method: "POST" }).catch(() => {});
        const [topics, attempts, reviews] = await Promise.all([
          read(topicsQuery("not_archived")),
          read(supabase.from("quiz_attempts").select("attempt_id, topic_id, score, submitted_at")
            .order("submitted_at", { ascending: false })),
          read(supabase.from("user_topic_review_features").select("topic_id, next_review_date")),
        ]);
        setData({ topics, attempts, reviews });
      } catch (error) {
        setData({ topics: [], attempts: [], reviews: [] });
        notify(error.message, "danger");
      }
    })();
  }, [notify]);

  if (!data) return <Spinner />;

  const reviewDates = new Map(data.reviews.map((r) => [r.topic_id, r.next_review_date]));
  const attempted = data.topics
    .map((topic) => {
      const mine = data.attempts.filter((a) => a.topic_id === topic.topic_id);
      return mine.length && {
        ...topic,
        latestScore: +mine[0].score.toFixed(1),
        latestAttemptId: mine[0].attempt_id,
        lastAttemptDate: mine[0].submitted_at,
        attemptCount: mine.length,
        nextReviewDate: reviewDates.get(topic.topic_id),
      };
    })
    .filter(Boolean);
  // The backend sets the status: "Weak" after a low score or an overdue review.
  const isWeak = (t) => t.topic_status === "Weak";
  const average = data.attempts.length
    ? +(data.attempts.reduce((sum, a) => sum + a.score, 0) / data.attempts.length).toFixed(1)
    : 0;

  const showCards = async (topic) => {
    setCards({ topic, list: [], loading: true });
    try {
      const { flashcards } = await api(`/attempts/${topic.latestAttemptId}/flashcards`, { method: "POST" });
      setCards((current) => current && { topic, list: flashcards, loading: false });
    } catch (error) {
      setCards(null);
      notify(error.message, "danger");
    }
  };

  const change = (id, patch) =>
    setData((d) => ({ ...d, topics: patch ? d.topics.map((t) => (t.topic_id === id ? { ...t, ...patch } : t)) : d.topics.filter((t) => t.topic_id !== id) }));

  const stats = [
    ["Quizzes Taken", data.attempts.length, BarChart2, "text-primary"],
    ["Average Score", `${average}/10`, TrendingUp, "text-success"],
    ["Last Activity", data.attempts[0] ? day(data.attempts[0].submitted_at) : "None yet", Clock, "text-info"],
    ["Weak Topics", attempted.filter(isWeak).length, TrendingDown, "text-danger"],
    ["Strong Topics", attempted.filter((t) => !isWeak(t)).length, TrendingUp, "text-success"],
  ];

  return (
    <div className="page">
      <h2 className="grad_text text-center mb-4">Study Metrics</h2>
      <div className="container mb-5">
        <div className="row g-3">
          {stats.map(([label, value, Icon, tone]) => (
            <div className="col-6 col-lg-4" key={label}>
              <div className="metric-card bg-dark p-3 rounded h-100">
                <div className="d-flex align-items-center"><Icon size={24} className={`me-2 ${tone}`} /><h5 className="mb-0">{label}</h5></div>
                <h4 className="mt-2">{value}</h4>
                {label === "Average Score" && <ProgressBar now={average * 10} variant="success" />}
              </div>
            </div>
          ))}
        </div>
      </div>

      <div className="container">
        {attempted.length === 0 && <p className="text-center text-white-50">Take an exam to see your weak and strong areas.</p>}
        {byFile(attempted).map((group) => {
          const weak = group.topics.filter(isWeak);
          const strong = group.topics.filter((t) => !isWeak(t));
          return (
            <section key={group.fileId} className="mb-5">
              <div className="d-flex align-items-center gap-2 mb-3">
                <h4 className="mb-0 text-break"><PackageSearch size={30} className="me-2" />{group.fileName}</h4>
                <button type="button" className="btn btn-sm btn-answer ms-auto flex-shrink-0"
                  onClick={() => setGraph({ name: group.fileName, weak, strong })}>
                  View graph analysis
                </button>
              </div>
              {[["Weak Areas", weak, TrendingDown, "text-danger"], ["Strong Areas", strong, TrendingUp, "text-success"]]
                .filter(([, list]) => list.length)
                .map(([heading, list, Icon, tone]) => (
                  <div key={heading}>
                    <h5 className="mb-3 mt-4"><Icon className={`me-2 ${tone}`} /><span className="grad_text">{heading}</span></h5>
                    <div className="row g-3">
                      {list.map((topic) => (
                        <div className="col-sm-6 col-xl-4" key={topic.topic_id}>
                          <TopicCard topic={topic} badge={isWeak(topic) ? "Weak" : "Strong"} date={day(topic.lastAttemptDate)}
                            onRenamed={(id, title) => change(id, { title })} onDeleted={(id) => change(id, null)}>
                            <div className="d-flex justify-content-between mb-2">
                              <strong className={isWeak(topic) ? "text-danger" : "text-success"}>{topic.latestScore}/10</strong>
                              <span className="small">{topic.attemptCount} attempt{topic.attemptCount !== 1 ? "s" : ""}</span>
                            </div>
                            <div className="d-flex justify-content-between">
                              <button type="button" className="btn btn-sm btn-outline-light" onClick={() => showCards(topic)}>
                                <Eye size={16} className="me-1" />Flashcards
                              </button>
                              {isWeak(topic) && (
                                <button type="button" className="btn btn-sm btn-answer" onClick={() => navigate(`/exam?topic=${topic.topic_id}`)}>
                                  Take Exam
                                </button>
                              )}
                            </div>
                            {topic.nextReviewDate && (
                              <p className="mt-3 mb-0 small"><Clock size={14} className="me-1" />Next review: <strong>{day(topic.nextReviewDate)}</strong></p>
                            )}
                          </TopicCard>
                        </div>
                      ))}
                    </div>
                  </div>
                ))}
            </section>
          );
        })}
      </div>

      <Modal show={!!graph} onHide={() => setGraph(null)} size="lg" centered contentClassName="bg-dark text-white">
        <Modal.Header closeButton closeVariant="white">
          <Modal.Title>Graph Analysis for <span className="grad_text">{graph?.name}</span></Modal.Title>
        </Modal.Header>
        <Modal.Body>{graph && <RadarGraph dataObj={graph} />}</Modal.Body>
      </Modal>

      {cards && (
        <FlashcardCarousel topic={cards.topic} flashcards={cards.list} isLoading={cards.loading} show onHide={() => setCards(null)} />
      )}
    </div>
  );
}
