import { useEffect, useRef, useState } from "react";
import { NavLink, Outlet, useLocation } from "react-router-dom";
import { Activity, Boxes, GraduationCap, KeyRound, LayoutDashboard, LogOut, Menu, PanelLeftClose, PanelLeftOpen, Settings, ShieldUser, TrendingUp, Waypoints } from "lucide-react";
import Avatar from "../components/Avatar";
import Brand from "../components/Brand";
import IconButton from "../components/IconButton";
import ThemeToggle from "../components/ThemeToggle";
import { ROLES } from "./format";
import { signOut, useAdmin } from "./session";

const MENU = [
  [LayoutDashboard, "Overview", "/admin"],
  [Boxes, "AI Providers", "/admin/providers"],
  [Waypoints, "Models & Routing", "/admin/models"],
  [KeyRound, "API Keys", "/admin/keys"],
  [TrendingUp, "Usage & Limits", "/admin/usage"],
  [GraduationCap, "Students", "/admin/students"],
  [ShieldUser, "Admin Members", "/admin/members"],
  [Activity, "Activity Log", "/admin/activity"],
  [Settings, "Settings", "/admin/settings"],
];

export default function AdminLayout() {
  const { me } = useAdmin();
  const { pathname } = useLocation();
  const [collapsed, setCollapsed] = useState(false);
  const [open, setOpen] = useState(false);
  const scroller = useRef(null);
  const Toggle = collapsed && !open ? PanelLeftOpen : PanelLeftClose;

  useEffect(() => { scroller.current?.scrollTo(0, 0); setOpen(false); }, [pathname]);
  useEffect(() => {
    if (!open) return;
    const close = (e) => { if (e.key === "Escape") setOpen(false); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [open]);

  return (
    <div className="shell admin">
      <a href="#main" className="skip-link">Skip to content</a>
      {open && <button type="button" className="scrim" aria-label="Close menu" onClick={() => setOpen(false)} />}
      <aside className={`sidebar ${open ? "open" : ""} ${collapsed && !open ? "collapsed" : ""}`} aria-label="Sidebar">
        <div className="sidebar-top">
          <span className="row-flex"><Brand to="/admin" /><span className="chip gold label">Admin</span></span>
          <IconButton label={open ? "Close menu" : collapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={() => open ? setOpen(false) : setCollapsed((v) => !v)}><Toggle size={19} /></IconButton>
        </div>
        <nav className="sidebar-scroll nav-list admin-nav" aria-label="Admin">
          {MENU.map(([Icon, label, path]) => (
            <NavLink key={path} to={path} end={path === "/admin"} className="nav-item" title={collapsed ? label : undefined}>
              <Icon /><span className="label">{label}</span>
            </NavLink>
          ))}
        </nav>
        <div className="sidebar-foot">
          <NavLink to="/admin/settings#account" className={() => "me"} title="Your account">
            <Avatar user={{ user_metadata: { full_name: me.name } }} />
            <span className="label" style={{ minWidth: 0 }}><strong>{me.name}</strong><span className="small muted">{ROLES[me.role]}</span></span>
          </NavLink>
          <ThemeToggle />
          <IconButton label="Sign out" onClick={signOut}><LogOut size={18} /></IconButton>
        </div>
      </aside>
      <div className="shell-main">
        <header className="topbar">
          <IconButton label="Open menu" onClick={() => setOpen(true)}><Menu size={22} /></IconButton>
          <Brand to="/admin" /><span className="chip gold">Admin</span>
          <span className="push"><ThemeToggle /></span>
        </header>
        <main id="main" tabIndex={-1} className="shell-scroll" ref={scroller} style={{ outline: 0 }}>
          <div className="page" key={pathname}>
            {me.role === "viewer" && <p className="note mb-3">You have read-only access.</p>}
            <Outlet />
          </div>
        </main>
      </div>
    </div>
  );
}
