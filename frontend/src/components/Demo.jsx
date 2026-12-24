import { useState } from "react";
import { Check } from "lucide-react";

const TABS = ["Chat", "Mind map", "Exam", "Flashcard"];
const STEPS = ["Light reactions", "Calvin cycle", "Chloroplast parts", "Limiting factors"];
const OPTIONS = ["In the thylakoid membrane", "In the stroma", "In the cell wall", "In the nucleus"];

function MapDemo() {
  const [done, setDone] = useState([0]);
  return (
    <>
      <div className="demo-map">
        <button type="button" onClick={() => setDone(done.length === STEPS.length ? [] : STEPS.map((_, i) => i))}>Photo&shy;synthesis</button>
        <ul>
          {STEPS.map((step, i) => (
            <li key={step} style={{ "--lean": `${(1.5 - i) * 24}deg` }}>
              <button type="button" aria-pressed={done.includes(i)} onClick={() => setDone(done.includes(i) ? done.filter((n) => n !== i) : [...done, i])}>
                {done.includes(i) && <Check size={16} className="accent" />}{step}
              </button>
            </li>
          ))}
        </ul>
      </div>
      <p className="small muted text-center" aria-live="polite">{done.length} of {STEPS.length} steps done. Tap one to tick it off.</p>
    </>
  );
}

function ExamDemo() {
  const [picked, setPicked] = useState(null);
  return (
    <>
      <strong>Where do the light reactions of photosynthesis happen?</strong>
      {OPTIONS.map((option, i) => (
        <button key={option} type="button" className={`option ${picked === i ? "chosen" : ""}`} aria-pressed={picked === i} onClick={() => setPicked(i)}>
          <span className="letter">{"ABCD"[i]}</span>{option}
        </button>
      ))}
      <p className={`small ${picked === null ? "muted" : picked === 0 ? "good" : "bad"}`} aria-live="polite">
        {picked === null ? "Go on, pick one." : picked === 0 ? "Correct. That membrane holds the chlorophyll." : "Not quite. Look for the membrane that holds chlorophyll."}
      </p>
    </>
  );
}

function CardDemo() {
  const [flipped, setFlipped] = useState(false);
  return (
    <button type="button" className={`flip flip-size ${flipped ? "flipped" : ""}`} onClick={() => setFlipped((v) => !v)} aria-label={flipped ? "Show the concept" : "Show the explanation"}>
      <span className="flip-inner">
        <span className="flip-face front"><span className="chip gold">Core concept</span><strong>What does the Calvin cycle make?</strong><span className="small muted">Tap to flip</span></span>
        <span className="flip-face back"><span className="chip gold">Key theory</span><span className="flip-text">It uses ATP and NADPH to turn carbon dioxide into a three-carbon sugar, G3P, which the plant builds into glucose.</span></span>
      </span>
    </button>
  );
}

/** A small, playable sample of the app for the home page. */
export default function Demo() {
  const [tab, setTab] = useState(TABS[0]);
  return (
    <section className="demo pop" aria-label="Try a sample">
      <div className="segmented demo-tabs" role="group" aria-label="Sample">
        {TABS.map((name) => <button key={name} type="button" className={tab === name ? "active" : ""} aria-pressed={tab === name} onClick={() => setTab(name)}>{name}</button>)}
      </div>
      <div className="demo-stage rise" key={tab}>
        {tab === "Chat" && (
          <>
            <p className="bubble">Explain photosynthesis like I’m five.</p>
            <div className="panel">
              <p className="row-flex mb-2"><img src="/favicon.png" alt="" width="24" height="23" /><strong>Recallo</strong></p>
              <p>A leaf is a tiny kitchen. Sunlight is the stove, and the ingredients are water from the roots and carbon dioxide from the air.</p>
              <p className="mt-2">It cooks them into sugar for the plant, and the leftover is the oxygen you breathe.</p>
            </div>
          </>
        )}
        {tab === "Mind map" && <MapDemo />}
        {tab === "Exam" && <ExamDemo />}
        {tab === "Flashcard" && <CardDemo />}
      </div>
    </section>
  );
}
