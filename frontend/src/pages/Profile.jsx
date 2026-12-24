import { useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import { LogOut, MessageCircle, Settings } from "lucide-react";
import ChangePassword from "../components/ChangePassword";
import DeleteProfile from "../components/DeleteProfile";
import ProfilePhoto from "../components/ProfilePhoto";
import { formatDay } from "../lib/study";
import { displayName, fullName } from "../lib/person";
import { supabase } from "../lib/supabase";
import { useAuth } from "../context/AuthContext";
import { useFeedback } from "../context/FeedbackContext";

const PROVIDERS = { email: "Email and password", google: "Google", github: "GitHub" };

export default function Profile() {
  const { user, signOut } = useAuth();
  const { notify } = useFeedback();
  const navigate = useNavigate();
  const [name, setName] = useState(fullName(user));
  const [saving, setSaving] = useState(false);

  const save = async (event) => {
    event.preventDefault();
    setSaving(true);
    const { error } = await supabase.auth.updateUser({ data: { full_name: name.trim() } });
    setSaving(false);
    notify(error ? error.message : "Profile saved.", error ? "danger" : "success");
  };

  const providers = user.app_metadata?.providers ?? [];
  return (
    <div className="page narrow">
      <header className="page-head"><div><h1>Profile</h1><p>Your account details.</p></div></header>
      <div className="stack">
        <section className="panel hero-glow row-flex wrap rise" style={{ gap: "1.25rem" }}>
          <ProfilePhoto user={user} />
          <div className="break" style={{ flex: "1 1 200px" }}>
            <h2>{displayName(user)}</h2>
            <p className="muted">{user.email}</p>
            <p className="small muted">Member since {formatDay(user.created_at)}</p>
          </div>
          <Link to="/chat" className="btn btn-ghost"><MessageCircle size={17} /> Return to chat</Link>
        </section>
        <form className="panel stack rise" style={{ "--i": 1 }} onSubmit={save}>
          <h2 className="panel-title m-0">Account details</h2>
          <div className="pair">
            <label className="field"><span>Display name</span>
              <input className="form-control" autoComplete="name" maxLength={80} placeholder="What should Recallo call you?" value={name} onChange={(e) => setName(e.target.value)} /></label>
            <label className="field"><span>Email address</span>
              <input className="form-control" value={user.email} readOnly /></label>
          </div>
          {providers.length > 0 && <p className="small muted">You sign in with {providers.map((p) => PROVIDERS[p] ?? p).join(" and ")}.</p>}
          <button className="btn btn-cs justify-self-end" disabled={saving || name.trim() === fullName(user)}>{saving ? "Saving…" : "Save changes"}</button>
        </form>
        <ChangePassword user={user} />
        <DeleteProfile user={user} />
        <section className="panel setting rise" style={{ "--i": 3 }}>
          <div><h2 className="panel-title">Done for today?</h2><p className="muted">Your topics, chats and scores stay saved.</p></div>
          <div className="row-flex wrap">
            <Link to="/settings" className="btn btn-ghost"><Settings size={17} /> Settings</Link>
            <button type="button" className="btn btn-danger" onClick={() => signOut().then(() => navigate("/signin"))}><LogOut size={17} /> Sign out</button>
          </div>
        </section>
      </div>
    </div>
  );
}
