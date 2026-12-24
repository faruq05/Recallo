import { useState } from "react";
import { Navigate, useSearchParams } from "react-router-dom";
import { Eye, EyeOff } from "lucide-react";
import Brand from "../components/Brand";
import IconButton from "../components/IconButton";
import Spinner from "../components/Spinner";
import ThemeToggle from "../components/ThemeToggle";
import { linkError, supabase } from "../lib/supabase";
import { useAuth } from "../context/AuthContext";
import "../styles/public.css";

const redirectTo = `${window.location.origin}/signin`;

const VIEWS = {
  sign_in: { title: "Welcome back", text: "Sign in to pick up where you left off.", action: "Sign in" },
  sign_up: { title: "Start learning smarter", text: "Create a free account to save your chats, topics and scores.", action: "Create account" },
  forgot: { title: "Reset your password", text: "We’ll email you a link to choose a new one.", action: "Send reset link" },
  update: { title: "Choose a new password", text: "Then you’re back in.", action: "Save password" },
};

// GitHub and Google marks, because the icon set has no brand logos.
const GoogleMark = () => (
  <svg width="18" height="18" viewBox="0 0 48 48" aria-hidden="true">
    <path fill="#EA4335" d="M24 9.5c3.5 0 6.7 1.2 9.2 3.6l6.9-6.9A24 24 0 0 0 2.6 13.2l8 6.2C12.5 13.7 17.7 9.5 24 9.5z" />
    <path fill="#4285F4" d="M47 24.6c0-1.6-.2-3.1-.4-4.6H24v9h12.9a11 11 0 0 1-4.8 7.2l7.7 6C44.4 38 47 31.9 47 24.6z" />
    <path fill="#FBBC05" d="M10.5 28.6a14.5 14.5 0 0 1 0-9.2l-8-6.2a24 24 0 0 0 0 21.6z" />
    <path fill="#34A853" d="M24 48c6.5 0 11.9-2.1 15.9-5.8l-7.7-6c-2.2 1.5-4.9 2.3-8.2 2.3-6.3 0-11.6-4.2-13.5-9.9l-8 6.2A24 24 0 0 0 24 48z" />
  </svg>
);
const GithubMark = () => (
  <svg width="18" height="18" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
    <path d="M8 0a8 8 0 0 0-2.53 15.59c.4.07.55-.17.55-.38l-.01-1.49c-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82a7.5 7.5 0 0 1 4 0c1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48l-.01 2.2c0 .21.15.46.55.38A8 8 0 0 0 8 0z" />
  </svg>
);

export default function SignIn() {
  const { loading, user, recovering } = useAuth();
  const [params] = useSearchParams();
  const [chosen, setChosen] = useState(linkError || params.get("view") === "forgot" ? "forgot" : params.get("view") === "sign_up" ? "sign_up" : "sign_in");
  const [form, setForm] = useState({ name: "", email: "", password: "", confirm: "" });
  const [visible, setVisible] = useState(false);
  const [busy, setBusy] = useState(false);
  const [message, setMessage] = useState(linkError ? { bad: true, text: linkError } : null);

  if (loading) return <Spinner />;
  if (user && !recovering) return <Navigate to="/chat" replace />;

  const view = recovering ? "update" : chosen;
  const { title, text, action } = VIEWS[view];
  const field = (name) => ({ value: form[name], onChange: (e) => setForm((f) => ({ ...f, [name]: e.target.value })) });
  const show = (next) => { setChosen(next); setMessage(null); };

  const submit = async (event) => {
    event.preventDefault();
    if (view === "update" && form.password !== form.confirm) {
      setMessage({ bad: true, text: "The two passwords do not match." });
      return;
    }
    setBusy(true);
    setMessage(null);
    const email = form.email.trim();
    const { password } = form;
    const { data, error } = await {
      sign_in: () => supabase.auth.signInWithPassword({ email, password }),
      sign_up: () => supabase.auth.signUp({
        email, password, options: { emailRedirectTo: redirectTo, data: form.name.trim() ? { full_name: form.name.trim() } : {} },
      }),
      forgot: () => supabase.auth.resetPasswordForEmail(email, { redirectTo }),
      update: () => supabase.auth.updateUser({ password }),
    }[view]();
    setBusy(false);
    if (error) setMessage({ bad: true, text: error.message });
    else if (view === "forgot") setMessage({ text: "If that email has an account, a reset link is on its way." });
    else if (view === "sign_up" && !data.session) setMessage({ text: "Check your email for a link to confirm your account." });
  };

  const social = async (provider) => {
    setMessage(null);
    const { error } = await supabase.auth.signInWithOAuth({ provider, options: { redirectTo } });
    if (error) setMessage({ bad: true, text: error.message });
  };

  return (
    <main className="signin">
      <div className="signin-card panel pop">
        <div className="row-flex between"><Brand /><ThemeToggle /></div>
        <div key={view} className="rise">
          <h1>{title}</h1>
          <p className="muted mt-1">{text}</p>
        </div>

        {(view === "sign_in" || view === "sign_up") && (
          <>
            <div className="social">
              <button type="button" className="btn btn-ghost" onClick={() => social("google")}><GoogleMark /> Google</button>
              <button type="button" className="btn btn-ghost" onClick={() => social("github")}><GithubMark /> GitHub</button>
            </div>
            <div className="or small muted">or continue with email</div>
          </>
        )}

        <form className="stack" onSubmit={submit}>
          {view === "sign_up" && (
            <label className="field"><span>Your name</span>
              <input className="form-control" autoComplete="name" maxLength={80} placeholder="Optional" {...field("name")} /></label>
          )}
          {view !== "update" && (
            <label className="field"><span>Email address</span>
              <input className="form-control" type="email" autoComplete="email" required placeholder="you@university.edu" {...field("email")} /></label>
          )}
          {view !== "forgot" && (
            <div className="field">
              <div className="row-flex between small">
                <label htmlFor="password" style={{ fontWeight: 500 }}>{view === "update" ? "New password" : "Password"}</label>
                {view === "sign_in" && <button type="button" className="text-link" onClick={() => show("forgot")}>Forgot password?</button>}
              </div>
              <div className="password">
                <input id="password" className="form-control" type={visible ? "text" : "password"} required minLength={view === "sign_in" ? undefined : 6}
                  autoComplete={view === "sign_in" ? "current-password" : "new-password"} placeholder={view === "sign_in" ? "" : "At least 6 characters"} {...field("password")} />
                <IconButton label={visible ? "Hide password" : "Show password"} onClick={() => setVisible((v) => !v)}>{visible ? <EyeOff size={18} /> : <Eye size={18} />}</IconButton>
              </div>
            </div>
          )}
          {view === "update" && (
            <label className="field"><span>Confirm new password</span>
              <input className="form-control" type={visible ? "text" : "password"} autoComplete="new-password" required minLength={6} {...field("confirm")} /></label>
          )}
          {message && <p className={`note ${message.bad ? "bad" : "good"}`} role={message.bad ? "alert" : "status"}>{message.text}</p>}
          <button className="btn btn-cs btn-lg" disabled={busy}>{busy ? "One moment…" : action}</button>
        </form>

        {view === "sign_in" && <p className="text-center muted">New to Recallo? <button type="button" className="text-link" onClick={() => show("sign_up")}>Create an account</button></p>}
        {view === "sign_up" && <p className="text-center muted">Already have an account? <button type="button" className="text-link" onClick={() => show("sign_in")}>Sign in</button></p>}
        {view === "forgot" && <p className="text-center"><button type="button" className="text-link" onClick={() => show("sign_in")}>Back to sign in</button></p>}
      </div>
    </main>
  );
}
