import { useCallback, useEffect, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { ArrowLeft, ArrowRight, Check, PartyPopper, RefreshCw, RotateCcw, TriangleAlert } from "lucide-react";
import Celebration from "../components/Celebration";
import EmptyState from "../components/EmptyState";
import { Meter } from "../components/Meter";
import { api } from "../lib/api";
import { read } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";

// The first request for a deck writes it with AI, so never ask twice at the same time.
const pending = new Map();
function fetchDeck(attemptId) {
  if (!pending.has(attemptId)) {
    pending.set(attemptId, api(`/attempts/${attemptId}/flashcards`, { method: "POST" }).finally(() => pending.delete(attemptId)));
  }
  return pending.get(attemptId);
}

export default function FlashcardDeck() {
  const { attemptId } = useParams();
  const [index, setIndex] = useState(0);
  const [flipped, setFlipped] = useState(false);
  const [known, setKnown] = useState(() => new Set());

  const load = useCallback(async () => {
    const [{ flashcards }, attempt] = await Promise.all([
      fetchDeck(attemptId),
      read(supabase.from("quiz_attempts").select("topic_id, topics(title)").eq("attempt_id", attemptId).maybeSingle()),
    ]);
    return { cards: flashcards, topicId: attempt?.topic_id, title: attempt?.topics?.title ?? "Flashcards" };
  }, [attemptId]);
  const { data, error, reload } = useLoad(load);
  const count = data?.cards.length ?? 0;
  const finished = count > 0 && known.size === count;

  const go = useCallback((step) => {
    setFlipped(false);
    setIndex((i) => (i + step + count) % count);
  }, [count]);

  useEffect(() => {
    if (!count || finished) return;
    const press = (e) => {
      if (e.key === "ArrowRight") go(1);
      if (e.key === "ArrowLeft") go(-1);
      if (e.key === " " && !e.target.closest("button, a, input")) { e.preventDefault(); setFlipped((v) => !v); }
    };
    window.addEventListener("keydown", press);
    return () => window.removeEventListener("keydown", press);
  }, [count, finished, go]);

  const markKnown = () => {
    const next = new Set(known).add(index);
    setKnown(next);
    setFlipped(false);
    // Move to the next card that is still open.
    for (let step = 1; step < count; step++) {
      const at = (index + step) % count;
      if (!next.has(at)) { setIndex(at); break; }
    }
  };
  const restart = () => { setKnown(new Set()); setIndex(0); setFlipped(false); };

  const card = data?.cards[index];
  return (
    <div className="page narrow deck-page">
      <Link to="/flashcards" className="back-link"><ArrowLeft size={16} /> All decks</Link>
      {error ? (
        <EmptyState icon={TriangleAlert} title="This deck didn’t load" text={error.message}>
          <button type="button" className="btn btn-cs" onClick={reload}>Try again</button>
        </EmptyState>
      ) : !data ? (
        <div role="status">
          <div className="skeleton flip-size" />
          <p className="muted text-center mt-3">Getting your flashcards. A new deck takes a few seconds to write.</p>
        </div>
      ) : count === 0 ? (
        <EmptyState icon={RefreshCw} title="No flashcards for this exam" text="Take another exam on this topic to get a new deck." />
      ) : finished ? (
        <>
          <Celebration />
          <EmptyState icon={PartyPopper} title="Deck complete!" text={`You marked all ${count} cards as known. Take a new exam to see it in your score.`}>
            <div className="row-flex wrap" style={{ justifyContent: "center" }}>
              <button type="button" className="btn btn-ghost" onClick={restart}><RotateCcw size={17} /> Study again</button>
              {data.topicId && <Link to={`/exam?topic=${data.topicId}`} className="btn btn-cs">Take the exam</Link>}
            </div>
          </EmptyState>
        </>
      ) : (
        <>
          <header className="row-flex between mb-3">
            <h1 className="break">{data.title}</h1>
            <span className="chip gold num">Card {index + 1} of {count}</span>
          </header>
          <Meter value={(known.size / count) * 100} label="Cards you know" />
          <button type="button" className={`flip flip-size ${flipped ? "flipped" : ""}`} key={index} onClick={() => setFlipped((v) => !v)}
            aria-label={flipped ? "Show the concept" : "Show the explanation"}>
            <span className="flip-inner">
              <span className="flip-face front" aria-hidden={flipped}>
                <span className="chip gold">Core concept</span>
                <strong>{card.core_concept}</strong>
                <span className="small muted">Explain it in your own words, then tap to check</span>
              </span>
              <span className="flip-face back" aria-hidden={!flipped}>
                <span className="chip gold">Key theory</span>
                <span className="flip-text">{card.key_theory}</span>
                {card.common_mistake && <span className="note bad"><TriangleAlert size={18} /><span><strong>Common mistake:</strong> {card.common_mistake}</span></span>}
              </span>
            </span>
          </button>
          <p className="visually-hidden" aria-live="polite">{flipped ? `${card.key_theory} ${card.common_mistake ? `Common mistake: ${card.common_mistake}` : ""}` : card.core_concept}</p>
          <div className="deck-controls">
            <button type="button" className="btn btn-ghost" aria-label="Previous card" onClick={() => go(-1)}><ArrowLeft size={18} /></button>
            <button type="button" className="btn btn-ghost" onClick={() => setFlipped((v) => !v)}>Flip card</button>
            <button type="button" className="btn btn-cs" onClick={markKnown} disabled={known.has(index)}><Check size={18} /> {known.has(index) ? "Known" : "I know this"}</button>
            <button type="button" className="btn btn-ghost" aria-label="Next card" onClick={() => go(1)}><ArrowRight size={18} /></button>
          </div>
        </>
      )}
    </div>
  );
}
