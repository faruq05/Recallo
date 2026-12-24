import { NavLink, Link, useLocation } from "react-router-dom";
import {
  BookOpen, CalendarDays, ChartNoAxesCombined, CircleCheckBig, Files, FolderArchive, GalleryHorizontalEnd, ListTodo, MessageCircle, Microscope, Network,
  PanelLeftClose, PanelLeftOpen, Plus, Settings, Timer, TrendingUp,
} from "lucide-react";
import Brand from "./Brand";
import History from "./History";
import IconButton from "./IconButton";
import ThemeToggle from "./ThemeToggle";
import { useAuth } from "../context/AuthContext";
import { displayName, initials } from "../lib/person";

const menuItems = [
  { icon: MessageCircle, label: "Chat", path: "/chat" },
  { icon: BookOpen, label: "Topics", path: "/topics" },
  { icon: Timer, label: "Exams", path: "/exam" },
  { icon: GalleryHorizontalEnd, label: "Flashcards", path: "/flashcards" },
  { icon: Network, label: "Mind Maps", path: "/mindmaps" },
  { icon: ChartNoAxesCombined, label: "Study Metrics", path: "/studymetrics" },
  { icon: TrendingUp, label: "Progress", path: "/progress" },
  { icon: ListTodo, label: "To-do Board", path: "/todo" },
  { icon: CalendarDays, label: "Calendar", path: "/calendar" },
  { icon: Files, label: "PDF Library", path: "/library" },
  { icon: FolderArchive, label: "Archive", path: "/archive" },
  { icon: Settings, label: "Settings", path: "/settings" },
];

export default function Sidebar({ open, collapsed, onToggle, onClose, historyVersion }) {
  const { user } = useAuth();
  const { pathname } = useLocation();
  const Toggle = collapsed ? PanelLeftOpen : PanelLeftClose;

  return (
    <aside className={`sidebar ${open ? "open" : ""} ${collapsed ? "collapsed" : ""}`} aria-label="Sidebar">
      <div className="sidebar-top">
        <Brand />
        <IconButton label={open ? "Close menu" : collapsed ? "Expand sidebar" : "Collapse sidebar"} onClick={open ? onClose : onToggle}>
          <Toggle size={19} />
        </IconButton>
      </div>

      <Link to="/chat" className="btn btn-cs new-chat" title="New study chat" onClick={onClose}>
        <Plus size={18} /><span className="label">New study chat</span>
      </Link>

      {user ? (
        <div className="sidebar-scroll">
          <nav className="nav-list" aria-label="Main">
            {menuItems.map(({ icon: Icon, label, path }) => (
              <NavLink key={path} to={path} className="nav-item" title={collapsed ? label : undefined} onClick={onClose}>
                <Icon /><span className="label">{label}</span>
              </NavLink>
            ))}
          </nav>
          <History version={historyVersion} onOpen={onClose} />
        </div>
      ) : (
        <div className="sidebar-scroll">
          <div className="signed-out-card stack">
            <h3>There’s more inside</h3>
            <ul className="stack small muted" style={{ gap: ".5rem" }}>
              {["Topics from your PDFs", "Timed 10-question exams", "Mind maps and flashcards", "Reviews on the right day"].map((text) => (
                <li key={text} className="row-flex"><CircleCheckBig size={16} className="accent" />{text}</li>
              ))}
            </ul>
            <Link to="/signin?view=sign_up" className="btn btn-cs btn-sm">Create free account</Link>
            <Link to="/signin" className="btn btn-ghost btn-sm">Sign in</Link>
          </div>
        </div>
      )}

      {user && (
        <NavLink to="/research" className="research-link" title="Research Workspace" onClick={onClose}>
          <Microscope size={19} /><span className="label">Research</span>
        </NavLink>
      )}

      <div className="sidebar-foot">
        {user && (
          <Link to="/profile" className="me" title="Profile" onClick={onClose} aria-current={pathname === "/profile" ? "page" : undefined}>
            <span className="avatar" aria-hidden="true">{initials(user)}</span>
            <span className="label" style={{ minWidth: 0 }}>
              <strong>{displayName(user)}</strong>
              <span className="small muted">View profile</span>
            </span>
          </Link>
        )}
        <span className={user ? "" : "push"}><ThemeToggle /></span>
      </div>
    </aside>
  );
}
