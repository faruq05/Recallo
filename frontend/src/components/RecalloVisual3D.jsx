import { useEffect, useRef } from "react";
import * as THREE from "three";

/**
 * The Recallo orb: a liquid, wavy gold-rimmed sphere with two square eyes.
 * The eyes follow the pointer and blink; the body leans and bulges toward it, and a click ripples through it.
 * It pauses when scrolled out of view and stays still when reduced motion is on.
 */

const BODY_VERT = `
uniform float uTime;
uniform vec3 uDir;
uniform float uHover;
uniform float uPulse;
varying vec3 vN;
varying vec3 vView;
varying vec3 vPos;

void main() {
  vec3 base = normalize(position);
  float t = uTime;
  float wave = sin(position.x * 2.1 + t * 1.3) * sin(position.y * 2.3 - t * 1.1) * sin(position.z * 2.7 + t * 0.9);
  float bulge = max(0.0, dot(base, uDir)) * uHover;
  float ripple = uPulse * sin(length(position) * 7.0 - t * 14.0) * 0.5 + uPulse;
  vec3 p = position + base * (wave * 0.12 + bulge * 0.2 + ripple * 0.07);
  vec4 mv = modelViewMatrix * vec4(p, 1.0);
  vN = normalize(normalMatrix * normalize(p));
  vView = -mv.xyz;
  vPos = p;
  gl_Position = projectionMatrix * mv;
}`;

const BODY_FRAG = `
uniform float uTime;
uniform vec3 uBody;
uniform vec3 uRim;
uniform vec3 uLight;
varying vec3 vN;
varying vec3 vView;
varying vec3 vPos;

void main() {
  vec3 n = normalize(vN);
  vec3 v = normalize(vView);
  float fres = pow(1.0 - max(dot(n, v), 0.0), 2.0);
  vec3 col = mix(uBody, uRim, fres);
  vec3 h = normalize(uLight + v);
  float spec = pow(max(dot(n, h), 0.0), 40.0);
  col += spec * vec3(1.0, 0.96, 0.85) * 0.9;
  float sheen = 0.5 + 0.5 * sin(vPos.y * 4.0 + vPos.x * 2.5 - uTime * 1.8);
  col += fres * sheen * 0.18 * uRim;
  gl_FragColor = vec4(col, 1.0);
}`;

const PALETTE = {
  dark: { body: "#120e05", rim: "#edb437", eye: "#fff3d9", glow: 0.5, blend: THREE.AdditiveBlending },
  light: { body: "#fff6df", rim: "#c98a00", eye: "#2a1d00", glow: 0.25, blend: THREE.NormalBlending },
};

const reducedMotion = () => window.matchMedia("(prefers-reduced-motion: reduce)").matches;
const isLight = () => document.documentElement.dataset.theme === "light";

function glowTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 128;
  const ctx = canvas.getContext("2d");
  const grad = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, "rgba(255,230,160,1)");
  grad.addColorStop(0.35, "rgba(237,180,55,0.4)");
  grad.addColorStop(1, "rgba(237,180,55,0)");
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 128, 128);
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

function eyeTexture() {
  const canvas = document.createElement("canvas");
  canvas.width = canvas.height = 64;
  const ctx = canvas.getContext("2d");
  const r = 14;
  ctx.fillStyle = "#fff";
  ctx.beginPath();
  ctx.moveTo(r, 0);
  ctx.arcTo(64, 0, 64, 64, r);
  ctx.arcTo(64, 64, 0, 64, r);
  ctx.arcTo(0, 64, 0, 0, r);
  ctx.arcTo(0, 0, 64, 0, r);
  ctx.closePath();
  ctx.fill();
  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  return texture;
}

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

    const bodyMat = new THREE.ShaderMaterial({
      uniforms: {
        uTime: { value: 0 },
        uDir: { value: new THREE.Vector3(0, 0, 1) },
        uHover: { value: 0 },
        uPulse: { value: 0 },
        uBody: { value: new THREE.Color() },
        uRim: { value: new THREE.Color() },
        uLight: { value: new THREE.Vector3(-0.4, 0.6, 0.7).normalize() },
      },
      vertexShader: BODY_VERT,
      fragmentShader: BODY_FRAG,
    });
    const bodyGeo = new THREE.IcosahedronGeometry(1.5, 6);
    const body = new THREE.Mesh(bodyGeo, bodyMat);
    scene.add(body);

    const eyeGeo = new THREE.PlaneGeometry(0.34, 0.34);
    const eyeTex = eyeTexture();
    const eyeMat = new THREE.MeshBasicMaterial({ map: eyeTex, transparent: true, depthWrite: false });
    const eyes = [-0.42, 0.42].map((x) => {
      const eye = new THREE.Mesh(eyeGeo, eyeMat);
      eye.position.set(x, 0.12, 1.92);
      scene.add(eye);
      return eye;
    });

    const glowMat = new THREE.SpriteMaterial({ map: glowTexture(), transparent: true, depthWrite: false });
    const glow = new THREE.Sprite(glowMat);
    scene.add(glow);

    const pointer = { x: 0, y: 0, tx: 0, ty: 0, hover: 0, targetHover: 0 };
    const look = { x: 0, y: 0 };
    let pulse = 0;
    let time = 0;
    let blink = 0;
    let nextBlink = 2.5;
    let running = false;
    let raf = 0;
    let last = performance.now();
    let visible = true;

    const applyTheme = () => {
      const palette = PALETTE[isLight() ? "light" : "dark"];
      bodyMat.uniforms.uBody.value.set(palette.body);
      bodyMat.uniforms.uRim.value.set(palette.rim);
      eyeMat.color.set(palette.eye);
      glowMat.color.set(palette.rim);
      glowMat.blending = palette.blend;
      glowMat.userData.base = palette.glow;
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

      // Body leans a little toward the pointer and bulges on that side.
      body.rotation.y = pointer.x * 0.35 + Math.sin(time * 0.4) * 0.05;
      body.rotation.x = -pointer.y * 0.3;
      bodyMat.uniforms.uTime.value = time;
      bodyMat.uniforms.uDir.value.set(pointer.x, pointer.y, 0.6).normalize();
      bodyMat.uniforms.uHover.value = pointer.hover;
      bodyMat.uniforms.uPulse.value = pulse;
      bodyMat.uniforms.uLight.value.set(pointer.x * 0.8 - 0.4, pointer.y * 0.8 + 0.5, 0.7).normalize();

      // Eyes look toward the pointer and blink every few seconds.
      look.x += (pointer.x * 0.1 - look.x) * k;
      look.y += (pointer.y * 0.08 - look.y) * k;
      nextBlink -= dt;
      if (nextBlink <= 0 && blink <= 0) { blink = 1; nextBlink = 2.5 + Math.random() * 2.5; }
      blink = Math.max(0, blink - dt * 9);
      const open = (1 - Math.sin(Math.min(1, blink) * Math.PI) * 0.92) * (1 + pulse * 0.15);
      eyes.forEach((eye, i) => {
        eye.position.x = (i ? 0.42 : -0.42) + look.x;
        eye.position.y = 0.12 + look.y;
        eye.scale.set(1 + pulse * 0.1, open, 1);
      });

      glow.position.set(0, 0, -0.6);
      glowMat.opacity = glowMat.userData.base + pulse * 0.4 + pointer.hover * 0.12 + 0.05 * Math.sin(time * 2);
      glow.scale.setScalar(5 + pulse * 1.4 + pointer.hover * 0.5);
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
      if (!still) { pulse = 1; blink = 1; }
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
      bodyGeo.dispose();
      bodyMat.dispose();
      eyeGeo.dispose();
      eyeTex.dispose();
      eyeMat.dispose();
      glowMat.map.dispose();
      glowMat.dispose();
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
