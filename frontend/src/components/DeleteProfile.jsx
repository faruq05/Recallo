import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Trash2 } from "lucide-react";
import { api } from "../lib/api";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

// Three steps: are you sure, your password, and a final confirmation. Nothing is sent until the last one.
export default function DeleteProfile({ user }) {
  const { notify } = useFeedback();
  const navigate = useNavigate();
  const [step, setStep] = useState(0);
  const [password, setPassword] = useState("");
  const [problem, setProblem] = useState("");
  const [busy, setBusy] = useState(false);
  const hasPassword = user.app_metadata?.providers?.includes("email");

  const close = () => { setStep(0); setPassword(""); setProblem(""); };

  const remove = async (event) => {
    event.preventDefault();
    setBusy(true);
    setProblem("");
    try {
      await api("/account/delete", { method: "POST", body: { password } });
    } catch (error) {
      setBusy(false);
      setProblem(error.message);
      return;
    }
    await supabase.auth.signOut().catch(() => {});
    notify("Your profile has been deleted.");
    navigate("/signin", { replace: true });
  };

  if (step === 0) {
    return (
      <section className="panel setting rise" style={{ "--i": 4 }}>
        <div><h2 className="panel-title">Delete profile</h2><p className="muted">Permanently remove your account, topics, scores, chats and files. This can't be undone.</p></div>
        <button type="button" className="btn btn-danger" onClick={() => setStep(1)}><Trash2 size={17} /> Delete profile</button>
      </section>
    );
  }

  return (
    <form className="panel stack rise" style={{ "--i": 4 }} onSubmit={step === 2 ? remove : (e) => { e.preventDefault(); setStep(step + 1); }} aria-labelledby="delete-title">
      <h2 id="delete-title" className="panel-title m-0">{step === 1 ? "Are you sure you want to delete your profile?" : step === 2 && hasPassword ? "Enter your password" : "Delete your profile for good?"}</h2>

      {step === 1 && <p className="muted">Everything Recallo keeps for you will be removed.</p>}

      {step === 2 && (hasPassword ? (
        <label className="field"><span>Password</span>
          <input className="form-control" type="password" autoComplete="current-password" required value={password}
            onChange={(e) => { setProblem(""); setPassword(e.target.value); }} /></label>
      ) : (
        <p className="note bad" role="alert">This account signs in with Google or GitHub only. Set a password under Change password first, then come back here.</p>
      ))}

      {step === 3 && <p className="muted">Your topics, exams, scores, chats, to-dos, mind maps, research and stored PDFs will be deleted. This can't be undone.</p>}

      {problem && <p className="note bad" role="alert">{problem}</p>}

      <div className="row-flex wrap justify-self-end">
        <button type="button" className="btn btn-ghost" onClick={close} disabled={busy}>Cancel</button>
        {step === 1 && <button type="submit" className="btn btn-danger">Yes, continue</button>}
        {step === 2 && hasPassword && <button type="submit" className="btn btn-danger" disabled={!password}>Continue</button>}
        {step === 3 && <button type="submit" className="btn btn-danger" disabled={busy}>{busy ? "Deleting…" : "Delete profile"}</button>}
      </div>
    </form>
  );
}
