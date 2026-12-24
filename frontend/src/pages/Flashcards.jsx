import { Link } from "react-router-dom";
import { ArrowRight, GalleryHorizontalEnd } from "lucide-react";
import EmptyState from "../components/EmptyState";
import Loaded from "../components/Loaded";
import { read, topicsQuery } from "../lib/data";
import { formatDay, formatScore, toneOf } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";

/** One deck for each topic, made from its latest exam. */
async function loadDecks() {
  const [topics, attempts] = await Promise.all([
    read(topicsQuery("not_archived")),
    read(supabase.from("quiz_attempts").select("attempt_id, topic_id, score, submitted_at").order("submitted_at", { ascending: false })),
  ]);
  const latest = new Map();
  for (const attempt of attempts) if (!latest.has(attempt.topic_id)) latest.set(attempt.topic_id, attempt);
  // Lowest scores first: those decks help most.
  return topics.filter((t) => latest.has(t.topic_id)).map((t) => ({ ...t, ...latest.get(t.topic_id) })).sort((a, b) => a.score - b.score);
}

export default function Flashcards() {
  const state = useLoad(loadDecks);
  return (
    <div className="page">
      <header className="page-head">
        <div>
          <h1>Flashcards</h1>
          <p>Every exam becomes a deck, starting with what you missed.</p>
        </div>
      </header>
      <Loaded state={state} label="Loading decks">
        {(decks) => decks.length === 0 ? (
          <EmptyState icon={GalleryHorizontalEnd} title="No decks yet" text="Finish an exam and Recallo makes flashcards from your answers.">
            <Link to="/exam" className="btn btn-cs">Take an exam</Link>
          </EmptyState>
        ) : (
          <div className="card-grid decks">
            {decks.map((deck, i) => (
              <Link key={deck.attempt_id} to={`/flashcards/${deck.attempt_id}`} className="deck rise" style={{ "--i": Math.min(i, 8) }}>
                <span className="panel deck-face">
                  <span className="row-flex between">
                    <span className={`chip ${toneOf(deck.score)}`}>Scored {formatScore(deck.score)}/10</span>
                    <span className="small muted">{formatDay(deck.submitted_at)}</span>
                  </span>
                  <strong className="break">{deck.title}</strong>
                  <span className="small muted break">{deck.file_name}</span>
                  <span className="text-link">Study deck <ArrowRight size={16} /></span>
                </span>
              </Link>
            ))}
          </div>
        )}
      </Loaded>
    </div>
  );
}
