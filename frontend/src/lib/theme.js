import { useSyncExternalStore } from "react";

const root = document.documentElement;
const listeners = new Set();
const read = () => root.dataset.theme || "dark";

function setTheme(theme) {
  root.dataset.theme = theme;
  root.dataset.bsTheme = theme;
  document.querySelector('meta[name="theme-color"]')?.setAttribute("content", theme === "light" ? "#f9f9f9" : "#171717");
  try { localStorage.setItem("recallo-theme", theme); } catch { /* storage blocked: the choice lasts until reload */ }
  listeners.forEach((listener) => listener());
}

const subscribe = (listener) => {
  listeners.add(listener);
  return () => listeners.delete(listener);
};

/** The current theme and a function that switches it. index.html applies the saved one on load. */
export function useTheme() {
  const theme = useSyncExternalStore(subscribe, read);
  return { theme, toggle: () => setTheme(theme === "dark" ? "light" : "dark") };
}
