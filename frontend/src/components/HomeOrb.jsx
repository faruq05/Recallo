import { lazy, Suspense, useEffect, useRef, useState } from "react";
import "../home-orb.css";

const RecalloVisual3D = lazy(() => import("./RecalloVisual3D"));

const hasWebGL = () => !!document.createElement("canvas").getContext("webgl2");

/**
 * The Recallo orb drifting behind the home page. It is only decoration: it takes no clicks.
 * With a mouse it eases after the cursor; on touch screens it floats gently on its own.
 */
export default function HomeOrb() {
  const box = useRef(null);
  const [show] = useState(hasWebGL);
  const [size] = useState(() => (window.innerWidth < 576 ? 220 : 340));

  useEffect(() => {
    const orb = box.current;
    const mouse = window.matchMedia("(hover: hover) and (pointer: fine)");
    const still = window.matchMedia("(prefers-reduced-motion: reduce)");
    if (!orb || !mouse.matches || still.matches) return;

    const at = { x: window.innerWidth * 0.62, y: window.innerHeight * 0.5 };
    const to = { ...at };
    let frame = 0;
    let last = 0;
    const paint = () => { orb.style.transform = `translate3d(${at.x - size / 2}px, ${at.y - size / 2}px, 0)`; };
    const step = (now) => {
      // Ease by elapsed time, so the delay feels the same at any frame rate.
      const share = 1 - Math.exp(-Math.min(now - last, 50) / 450);
      last = now;
      at.x += (to.x - at.x) * share;
      at.y += (to.y - at.y) * share;
      paint();
      // Rest once it has arrived.
      frame = Math.hypot(to.x - at.x, to.y - at.y) > 0.5 ? requestAnimationFrame(step) : 0;
    };
    const follow = (event) => {
      to.x = event.clientX;
      to.y = event.clientY;
      if (!frame) {
        last = performance.now();
        frame = requestAnimationFrame(step);
      }
    };
    paint();
    window.addEventListener("pointermove", follow, { passive: true });
    return () => {
      window.removeEventListener("pointermove", follow);
      cancelAnimationFrame(frame);
    };
  }, [size]);

  if (!show) return null;
  return (
    <div ref={box} className="home-orb" style={{ width: size, height: size }} aria-hidden="true">
      <div className="home-orb-float">
        <Suspense fallback={null}><RecalloVisual3D size={size} /></Suspense>
      </div>
    </div>
  );
}
