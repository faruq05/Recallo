import { Suspense, useEffect, useRef, useState } from "react";
import { Link, NavLink, Outlet, useLocation } from "react-router-dom";
import { BookOpen, ChartNoAxesCombined, ListTodo, Menu, MessageCircle } from "lucide-react";
import Brand from "./Brand";
import IconButton from "./IconButton";
import Sidebar from "./Sidebar";
import Spinner from "./Spinner";
import ThemeToggle from "./ThemeToggle";
import { useAuth } from "../context/AuthContext";

const TABS = [
  [MessageCircle, "Chat", "/chat"],
  [BookOpen, "Topics", "/topics"],
  [ChartNoAxesCombined, "Metrics", "/studymetrics"],
  [ListTodo, "To-do", "/todo"],
];

/** The frame around every app page: sidebar, phone navigation and the page itself. */
export default function AppLayout() {
  const { user } = useAuth();
  const { pathname } = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const [menuOpen, setMenuOpen] = useState(false);
  const [historyVersion, setHistoryVersion] = useState(0);
  const scroller = useRef(null);
  const section = pathname.split("/")[1];

  useEffect(() => { scroller.current?.scrollTo(0, 0); }, [pathname]);

  useEffect(() => {
    if (!menuOpen) return;
    const close = (e) => { if (e.key === "Escape") setMenuOpen(false); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [menuOpen]);

  return (
    <div className="shell">
      <a href="#main" className="skip-link">Skip to content</a>
      {menuOpen && <button type="button" className="scrim" aria-label="Close menu" onClick={() => setMenuOpen(false)} />}
      <Sidebar open={menuOpen} collapsed={collapsed && !menuOpen} onToggle={() => setCollapsed((v) => !v)}
        onClose={() => setMenuOpen(false)} historyVersion={historyVersion} />

      <div className="shell-main">
        <header className="topbar">
          <IconButton label="Open menu" onClick={() => setMenuOpen(true)}><Menu size={22} /></IconButton>
          <Brand />
          <span className="push"><ThemeToggle /></span>
          {!user && <Link to="/signin" className="btn btn-cs btn-sm">Sign in</Link>}
        </header>
        <main id="main" tabIndex={-1} className="shell-scroll" ref={scroller} style={{ outline: 0 }}>
          <Suspense key={section} fallback={<Spinner />}>
            <Outlet context={{ refreshHistory: () => setHistoryVersion((v) => v + 1) }} />
          </Suspense>
        </main>
        {user && (
          <nav className="tabbar" aria-label="Quick navigation">
            {TABS.map(([Icon, label, path]) => <NavLink key={path} to={path}><Icon />{label}</NavLink>)}
            <button type="button" onClick={() => setMenuOpen(true)}><Menu />More</button>
          </nav>
        )}
      </div>
    </div>
  );
}
