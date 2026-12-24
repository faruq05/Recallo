const PIECES = Array.from({ length: 36 }, (_, i) => ({
  left: `${(i * 37) % 100}%`,
  animationDelay: `${(i % 9) * 70}ms`,
  animationDuration: `${1700 + ((i * 53) % 900)}ms`,
  background: ["#edb437", "#fff3d9", "#e49c00", "#28a745"][i % 4],
  "--drift": `${((i * 29) % 160) - 80}px`,
}));

/** A short burst of confetti for a great score. */
export default function Celebration() {
  return <div className="confetti" aria-hidden="true">{PIECES.map((style, i) => <i key={i} style={style} />)}</div>;
}
