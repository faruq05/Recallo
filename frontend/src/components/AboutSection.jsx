import { useEffect, useRef } from "react";

const TEXT = "Recallo is an intelligent, AI powered learning companion designed to revolutionize how you retain knowledge.";

/** A sentence that lights up word by word as it scrolls into view. */
export default function AboutSection() {
  const box = useRef(null);

  useEffect(() => {
    const words = [...box.current.children];
    let frame = 0;
    const paint = () => {
      frame = 0;
      const { top, height } = box.current.getBoundingClientRect();
      const start = window.innerHeight * 0.9;
      const share = (start - top) / (start - window.innerHeight * 0.35 + height * 0.5);
      words.forEach((word, i) => { word.style.color = share * words.length > i ? "var(--ink-strong)" : ""; });
    };
    const queue = () => { frame ||= requestAnimationFrame(paint); };
    paint();
    window.addEventListener("scroll", queue, { passive: true });
    window.addEventListener("resize", queue);
    return () => {
      cancelAnimationFrame(frame);
      window.removeEventListener("scroll", queue);
      window.removeEventListener("resize", queue);
    };
  }, []);

  return (
    <h2 className="about-text" aria-label={TEXT}>
      <span ref={box} aria-hidden="true">
        {TEXT.split(" ").map((word, i) => <span key={i} className="about-word">{word} </span>)}
      </span>
    </h2>
  );
}
