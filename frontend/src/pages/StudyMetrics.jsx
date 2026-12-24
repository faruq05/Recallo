import { useState } from "react";
import { Link } from "react-router-dom";
import { Bar, BarChart, Cell, LabelList, ResponsiveContainer, XAxis } from "recharts";
import { CalendarClock, ChartNoAxesCombined, FileText, Flame, GalleryHorizontalEnd, Gauge, ListChecks, Timer, TrendingDown, TrendingUp } from "lucide-react";
import { Modal } from "react-bootstrap";
import EmptyState from "../components/EmptyState";
import Loaded from "../components/Loaded";
import { Meter } from "../components/Meter";
import RadarGraph from "../components/RadarGraph";
import TopicCard from "../components/TopicCard";
import { api } from "../lib/api";
import { byFile, read, topicsQuery } from "../lib/data";
import { examStreak, formatDay, formatScore, lastWeek, plural, reviewLabel, toneOf } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";

async function loadMetrics() {
  await api("/reviews/refresh", { method: "POST" }).catch(() => {});
  const [topics, attempts, reviews] = await Promise.all([
    read(topicsQuery("not_archived")),
    read(supabase.from("quiz_attempts").select("attempt_id, topic_id, score, submitted_at").order("submitted_at", { ascending: false })),
    read(supabase.from("user_topic_review_features").select("topic_id, next_review_date")),
  ]);
  return { topics, attempts, reviews };
}

// The backend sets the status: "Weak" after a low score or an overdue review.
const isWeak = (t) => t.topic_status === "Weak";

function withResults({ topics, attempts, reviews }) {
  const reviewDates = new Map(reviews.map((r) => [r.topic_id, r.next_review_date]));
  return topics.flatMap((topic) => {
    const mine = attempts.filter((a) => a.topic_id === topic.topic_id);
    return mine.length ? [{
      ...topic,
      latestScore: formatScore(mine[0].score),
      latestAttemptId: mine[0].attempt_id,
      lastAttemptDate: mine[0].submitted_at,
      attemptCount: mine.length,
      nextReviewDate: reviewDates.get(topic.topic_id),
    }] : [];
  });
}

function Overview({ attempts, attempted }) {
  const average = attempts.length ? formatScore(attempts.reduce((sum, a) => sum + a.score, 0) / attempts.length) : 0;
  const weak = attempted.filter(isWeak).length;
  const week = lastWeek(attempts);
  const weekTotal = week.reduce((sum, d) => sum + d.exams, 0);
  const upcoming = attempted.filter((t) => t.nextReviewDate).sort((a, b) => a.nextReviewDate.localeCompare(b.nextReviewDate)).slice(0, 5);
  const stats = [
    ["Exam streak", plural(examStreak(attempts), "day"), Flame],
    ["Exams taken", attempts.length, ListChecks],
    ["Average score", `${average}/10`, Gauge],
    ["Strong topics", attempted.length - weak, TrendingUp],
    ["Weak topics", weak, TrendingDown],
    ["Last activity", formatDay(attempts[0].submitted_at), CalendarClock],
  ];
  return (
    <>
      <div className="stat-grid">
        {stats.map(([label, value, Icon], i) => (
          <div className="stat rise" style={{ "--i": i }} key={label}>
            <span className="label"><Icon size={16} className="accent" />{label}</span>
            <span className={`value num ${label === "Last activity" ? "text" : ""}`}>{value}</span>
            {label === "Average score" && <Meter value={average * 10} tone={toneOf(average)} label="Average score" />}
          </div>
        ))}
      </div>
      <div className="pair mt-4">
        <section className="panel rise" style={{ "--i": 3 }}>
          <h2 className="panel-title">Last 7 days</h2>
          <p className="muted small">{weekTotal ? `${plural(weekTotal, "exam")} this week. Keep the rhythm going.` : "No exams this week. A 10-minute one restarts your rhythm."}</p>
          <div role="img" aria-label={`Exams by day: ${week.map((d) => `${d.day} ${d.exams}`).join(", ")}`}>
            <ResponsiveContainer width="100%" height={180}>
              <BarChart data={week} margin={{ top: 24, left: 0, right: 0, bottom: 0 }} barCategoryGap="28%">
                <XAxis dataKey="day" stroke="var(--muted)" tick={{ fontSize: 13 }} tickLine={false} axisLine={{ stroke: "var(--line)" }} />
                <Bar dataKey="exams" radius={[4, 4, 0, 0]} maxBarSize={40}>
                  {week.map((d) => <Cell key={d.day} fill={d.today ? "var(--gold)" : "var(--bar-past)"} />)}
                  <LabelList dataKey="exams" position="top" fill="var(--ink)" fontSize={13} formatter={(n) => n || ""} />
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
        <section className="panel rise" style={{ "--i": 4 }}>
          <h2 className="panel-title">Upcoming reviews</h2>
          {upcoming.length === 0 ? <p className="muted">Reviews show up here after an exam.</p> : (
            <ul className="rows">
              {upcoming.map((t) => {
                const review = reviewLabel(t.nextReviewDate);
                return (
                  <li key={t.topic_id}>
                    <Link to={`/topics/${t.topic_id}`} className="break">{t.title}</Link>
                    <span className={`chip push ${review.due ? "bad" : ""}`}>{review.text}</span>
                  </li>
                );
              })}
            </ul>
          )}
        </section>
      </div>
    </>
  );
}

export default function StudyMetrics() {
  const state = useLoad(loadMetrics);
  const [graph, setGraph] = useState(null);

  const change = (id, patch) => state.setData((d) => ({
    ...d, topics: patch ? d.topics.map((t) => (t.topic_id === id ? { ...t, ...patch } : t)) : d.topics.filter((t) => t.topic_id !== id),
  }));

  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Study Metrics</h1>
          <p>What you know, what needs work, and when to review it.</p>
        </div>
      </header>
      <Loaded state={state} label="Loading metrics">
        {(data) => {
          const attempted = withResults(data);
          if (!data.attempts.length) {
            return (
              <EmptyState icon={ChartNoAxesCombined} title="Your metrics start with one exam" text="Take an exam to see your weak and strong areas.">
                <Link to="/exam" className="btn btn-cs">Take an exam</Link>
              </EmptyState>
            );
          }
          return (
            <>
              <Overview attempts={data.attempts} attempted={attempted} />
              {byFile(attempted).map((group) => {
                const weak = group.topics.filter(isWeak);
                const strong = group.topics.filter((t) => !isWeak(t));
                return (
                  <section key={group.fileId}>
                    <div className="group-head">
                      <h2><FileText size={20} />{group.fileName}</h2>
                      <button type="button" className="btn btn-sm btn-ghost" onClick={() => setGraph({ name: group.fileName, weak, strong })}>
                        <ChartNoAxesCombined size={16} /> View graph analysis
                      </button>
                    </div>
                    {[["Weak areas", weak, TrendingDown, "bad"], ["Strong areas", strong, TrendingUp, "good"]].filter(([, list]) => list.length).map(([heading, list, Icon, tone]) => (
                      <div key={heading} className="mb-4">
                        <h3 className="row-flex panel-title"><Icon size={19} className={tone} />{heading}</h3>
                        <div className="card-grid">
                          {list.map((topic) => (
                            <TopicCard key={topic.topic_id} topic={topic} badge={isWeak(topic) ? "Weak" : "Strong"} date={formatDay(topic.lastAttemptDate)}
                              onRenamed={(id, title) => change(id, { title })} onDeleted={(id) => change(id, null)}>
                              <div className="row-flex between small mb-2">
                                <strong className="num">{topic.latestScore}/10</strong>
                                <span className="muted">{plural(topic.attemptCount, "attempt")}</span>
                              </div>
                              <Meter value={topic.latestScore * 10} tone={toneOf(topic.latestScore)} label={`Latest score for ${topic.title}`} />
                              {topic.nextReviewDate && <p className="small muted mt-2 row-flex"><CalendarClock size={15} /> Next review: {reviewLabel(topic.nextReviewDate).text}</p>}
                              <div className="row-flex wrap mt-3">
                                <Link to={`/flashcards/${topic.latestAttemptId}`} className="btn btn-sm btn-ghost"><GalleryHorizontalEnd size={16} /> Flashcards</Link>
                                {isWeak(topic) && <Link to={`/exam?topic=${topic.topic_id}`} className="btn btn-sm btn-cs"><Timer size={16} /> Take exam</Link>}
                              </div>
                            </TopicCard>
                          ))}
                        </div>
                      </div>
                    ))}
                  </section>
                );
              })}
            </>
          );
        }}
      </Loaded>
      <Modal show={!!graph} onHide={() => setGraph(null)} size="lg" centered scrollable aria-labelledby="radar-title">
        <Modal.Header closeButton><Modal.Title id="radar-title" className="break">{graph?.name}</Modal.Title></Modal.Header>
        <Modal.Body>{graph && <RadarGraph dataObj={graph} />}</Modal.Body>
      </Modal>
    </div>
  );
}
