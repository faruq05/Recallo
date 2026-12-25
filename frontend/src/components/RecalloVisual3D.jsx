import { useEffect, useRef } from "react";
import * as THREE from "three";

/** Shared shader pieces: the sphere breathes, leans toward the pointer and ripples outward on a click. */
const UNIFORMS = `
uniform float uTime;
uniform vec2 uPointer;
uniform float uHover;
uniform float uPulse;
`;

const WARP = `
vec3 warp(vec3 p, out float wave) {
  float n = sin(p.x * 3.0 + uTime * 1.6) * 0.05
          + sin(p.y * 4.0 - uTime * 1.2) * 0.045
          + sin(p.z * 5.0 + uTime * 2.0) * 0.035;
  float front = (1.0 - uPulse) * 2.6;
  wave = exp(-pow((length(p) - front) * 5.0, 2.0)) * uPulse;
  float lean = dot(p.xy, uPointer) * 0.12 * uHover;
  return p * (1.0 + n * (0.8 + uHover * 0.6) + wave * 0.22 + lean);
}
`;

const LINE_VERT = `${UNIFORMS}
varying float vH;
varying float vWave;
${WARP}
void main() {
  float w;
  vec3 p = warp(position, w);
  vH = clamp(p.y * 0.35 + 0.5, 0.0, 1.0);
  vWave = w;
  gl_Position = projectionMatrix * modelViewMatrix * vec4(p, 1.0);
}`;

const LINE_FRAG = `
uniform float uTime;
uniform float uOpacity;
uniform vec3 uA;
uniform vec3 uB;
varying float vH;
varying float vWave;
void main() {
  float s = 0.5 + 0.5 * sin(vH * 10.0 - uTime * 3.0);
  vec3 c = mix(uA, uB, vH) + vWave * 0.5;
  gl_FragColor = vec4(c, (0.35 + 0.45 * s + vWave * 0.8) * uOpacity);
}`;

const POINT_VERT = `${UNIFORMS}
uniform float uSize;
varying float vH;
varying float vWave;
${WARP}
void main() {
  float w;
  vec3 p = warp(position, w);
  vH = clamp(p.y * 0.35 + 0.5, 0.0, 1.0);
  vWave = w;
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = uSize * (1.0 + w * 1.5) * (7.0 / max(-mv.z, 0.1));
}`;

const POINT_FRAG = `
uniform float uOpacity;
uniform vec3 uA;
uniform vec3 uB;
varying float vH;
varying float vWave;
void main() {
  float d = length(gl_PointCoord - 0.5);
  if (d > 0.5) discard;
  float a = smoothstep(0.5, 0.0, d);
  gl_FragColor = vec4(mix(uA, uB, vH) + vWave * 0.5, a * (0.75 + vWave) * uOpacity);
}`;

const PALETTE = {
  dark: { a: "#edb437", b: "#fff3d9", glow: 0.5, blend: THREE.AdditiveBlending },
  light: { a: "#c98a00", b: "#7a4f00", glow: 0.3, blend: THREE.NormalBlending },
};

const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const isLight = () => document.documentElement.dataset.theme === "light";

function glowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(255,230,160,1)");
  grad.addColorStop(0.3, "rgba(237,180,55,0.45)");
  grad.addColorStop(1, "rgba(237,180,55,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

/**
 * The Recallo orb. It leans toward the pointer, flares on hover, ripples and spins on click,
 * and has two orbiting nodes. It pauses when scrolled out of view and stays still when
 * reduced motion is on.
 */
export default function RecalloVisual3D({ size = 150 }) {
  const wrapRef = useRef(null);

  useEffect(() => {
    const wrap = wrapRef.current;
    const still = reducedMotion();
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);

    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(40, 1, 0.1, 100);
    camera.position.set(0, 0, 7);

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    renderer.setPixelRatio(pixelRatio);
    renderer.setSize(size, size);
    renderer.setClearColor(0x000000, 0);
    renderer.domElement.style.display = "block";
    renderer.domElement.setAttribute("aria-hidden", "true");
    wrap.appendChild(renderer.domElement);

    const shared = {
      uTime: { value: 0 },
      uPointer: { value: new THREE.Vector2() },
      uHover: { value: 0 },
      uPulse: { value: 0 },
      uA: { value: new THREE.Color() },
      uB: { value: new THREE.Color() },
    };
    const lineMat = new THREE.ShaderMaterial({
      uniforms: { ...shared, uOpacity: { value: 0.9 } },
      vertexShader: LINE_VERT,
      fragmentShader: LINE_FRAG,
      wireframe: true,
      transparent: true,
      depthWrite: false,
    });
    const pointMat = new THREE.ShaderMaterial({
      uniforms: { ...shared, uOpacity: { value: 1 }, uSize: { value: 3.2 * pixelRatio } },
      vertexShader: POINT_VERT,
      fragmentShader: POINT_FRAG,
      transparent: true,
      depthWrite: false,
    });

    const geometry = new THREE.IcosahedronGeometry(1.6, 3);
    const core = new THREE.Group();
    core.add(new THREE.Mesh(geometry, lineMat), new THREE.Points(geometry, pointMat));
    scene.add(core);

    // Two orbit rings, each with a node that travels around it.
    const ringGeo = new THREE.TorusGeometry(2.2, 0.015, 8, 180);
    const nodeGeo = new THREE.SphereGeometry(0.09, 16, 16);
    const ringMat = new THREE.MeshBasicMaterial({ color: "#edb437", transparent: true, opacity: 0.6, depthWrite: false });
    const nodeMat = new THREE.MeshBasicMaterial({ color: "#fff3d9", transparent: true, depthWrite: false });
    const orbits = [
      { tilt: [1.2, 0, 0.3], speed: 1.4, node: new THREE.Mesh(nodeGeo, nodeMat) },
      { tilt: [0.25, 1.1, 1.0], speed: -0.9, node: new THREE.Mesh(nodeGeo, nodeMat) },
    ].map(({ tilt, speed, node }) => {
      const group = new THREE.Group();
      group.add(new THREE.Mesh(ringGeo, ringMat), node);
      group.rotation.set(...tilt);
      scene.add(group);
      return { group, node, speed };
    });

    const spriteMat = new THREE.SpriteMaterial({
      map: glowTexture(), transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    });
    const glow = new THREE.Sprite(spriteMat);
    scene.add(glow);

    const pointer = { x: 0, y: 0, tx: 0, ty: 0, hover: 0, targetHover: 0 };
    let pulse = 0;
    let spin = 0;
    let spinTarget = 0;
    let time = 0;
    let running = false;
    let raf = 0;
    let last = performance.now();
    let visible = true;

    const applyTheme = () => {
      const palette = PALETTE[isLight() ? "light" : "dark"];
      shared.uA.value.set(palette.a);
      shared.uB.value.set(palette.b);
      lineMat.blending = pointMat.blending = spriteMat.blending = palette.blend;
      spriteMat.userData.base = palette.glow;
    };
    applyTheme();
    const themeWatch = new MutationObserver(applyTheme);
    themeWatch.observe(document.documentElement, { attributeFilter: ["data-theme"] });

    const update = (dt) => {
      time += dt;
      const k = Math.min(1, dt * 6);
      pointer.x += (pointer.tx - pointer.x) * k;
      pointer.y += (pointer.ty - pointer.y) * k;
      pointer.hover += (pointer.targetHover - pointer.hover) * k;
      pulse = Math.max(0, pulse - dt * 0.9);
      spin += (spinTarget - spin) * Math.min(1, dt * 3);

      core.rotation.y = time * 0.22 + pointer.x * 0.7 + spin;
      core.rotation.x = -pointer.y * 0.5 + Math.sin(time * 0.5) * 0.08;

      orbits.forEach(({ group, node, speed }, i) => {
        group.rotation.z += dt * speed * 0.35 * (i ? -1 : 1);
        const a = time * speed + i;
        node.position.set(Math.cos(a) * 2.2, Math.sin(a) * 2.2, 0);
        node.scale.setScalar(1 + pulse * 1.5);
      });
      ringMat.opacity = 0.5 + pulse * 0.4 + pointer.hover * 0.15;

      shared.uTime.value = time;
      shared.uPointer.value.set(pointer.x, pointer.y);
      shared.uHover.value = pointer.hover;
      shared.uPulse.value = pulse;

      spriteMat.opacity = spriteMat.userData.base + pulse * 0.4 + pointer.hover * 0.12 + 0.06 * Math.sin(time * 2);
      glow.scale.setScalar(4.2 + pulse * 1.6 + pointer.hover * 0.4);
    };

    const draw = (dt) => {
      update(dt);
      renderer.render(scene, camera);
    };

    const frame = (now) => {
      const dt = Math.min((now - last) / 1000, 0.05);
      last = now;
      draw(dt);
      raf = requestAnimationFrame(frame);
    };
    const start = () => {
      if (running || still || !visible || document.hidden) return;
      running = true;
      last = performance.now();
      raf = requestAnimationFrame(frame);
    };
    const stop = () => {
      running = false;
      cancelAnimationFrame(raf);
    };
    draw(0);

    const place = (event) => {
      const rect = wrap.getBoundingClientRect();
      pointer.tx = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      pointer.ty = -(((event.clientY - rect.top) / rect.height) * 2 - 1);
    };
    const onEnter = (event) => { pointer.targetHover = 1; place(event); if (!running) draw(0.016); };
    const onMove = (event) => { place(event); if (!running) draw(0.016); };
    const onLeave = () => { pointer.targetHover = 0; pointer.tx = 0; pointer.ty = 0; if (!running) draw(0.016); };
    const onClick = () => {
      if (!still) pulse = 1;
      spinTarget += Math.PI;
      if (!running) draw(0.016);
    };
    wrap.addEventListener("pointerenter", onEnter);
    wrap.addEventListener("pointermove", onMove);
    wrap.addEventListener("pointerleave", onLeave);
    wrap.addEventListener("click", onClick);

    const onVisibility = () => (document.hidden ? stop() : start());
    document.addEventListener("visibilitychange", onVisibility);
    const seen = new IntersectionObserver(([entry]) => {
      visible = entry.isIntersecting;
      if (visible) start(); else stop();
    });
    seen.observe(wrap);
    start();

    return () => {
      stop();
      seen.disconnect();
      themeWatch.disconnect();
      document.removeEventListener("visibilitychange", onVisibility);
      wrap.removeEventListener("pointerenter", onEnter);
      wrap.removeEventListener("pointermove", onMove);
      wrap.removeEventListener("pointerleave", onLeave);
      wrap.removeEventListener("click", onClick);
      geometry.dispose();
      ringGeo.dispose();
      nodeGeo.dispose();
      ringMat.dispose();
      nodeMat.dispose();
      lineMat.dispose();
      pointMat.dispose();
      spriteMat.map.dispose();
      spriteMat.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      renderer.domElement.remove();
    };
  }, [size]);

  return (
    <div
      ref={wrapRef}
      className="orb"
      style={{ width: size, height: size, touchAction: "pan-y", cursor: "pointer" }}
      title="Tap the orb"
    />
  );
}
