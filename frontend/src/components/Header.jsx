import { useState } from "react";
import { Link, NavLink } from "react-router-dom";
import { Menu, X } from "lucide-react";
import Brand from "./Brand";
import IconButton from "./IconButton";
import ThemeToggle from "./ThemeToggle";
import { useAuth } from "../context/AuthContext";
import "../styles/public.css";

export default function Header() {
  const { user } = useAuth();
  const [open, setOpen] = useState(false);
  return (
    <header className="site-header">
      <div className="site-wide">
        <Brand />
        <nav className={`site-nav segmented ${open ? "open" : ""}`} aria-label="Main" onClick={() => setOpen(false)}>
          <NavLink to="/" end>Home</NavLink>
          <Link to="/#about">About</Link>
          <NavLink to="/features">Features</NavLink>
          <NavLink to="/developers">Developers</NavLink>
        </nav>
        <div className="row-flex">
          <ThemeToggle />
          {user ? <Link to="/chat" className="btn btn-cs">Open Recallo</Link> : (
            <>
              <Link to="/signin" className="btn btn-ghost sign-in">Sign in</Link>
              <Link to="/signin?view=sign_up" className="btn btn-cs">Get started</Link>
            </>
          )}
          <IconButton label={open ? "Close menu" : "Open menu"} className="menu-button" aria-expanded={open} onClick={() => setOpen((v) => !v)}>
            {open ? <X size={22} /> : <Menu size={22} />}
          </IconButton>
        </div>
      </div>
    </header>
  );
}
