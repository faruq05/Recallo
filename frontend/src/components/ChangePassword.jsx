import { useState } from "react";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export default function ChangePassword({ user }) {
  const { notify } = useFeedback();
  const [form, setForm] = useState({ password: "", confirm: "" });
  const [problem, setProblem] = useState("");
  const [saving, setSaving] = useState(false);
  const hasPassword = user.app_metadata?.providers?.includes("email");
  const field = (name) => ({
    type: "password", autoComplete: "new-password", required: true, minLength: 6, value: form[name],
    onChange: (e) => { setProblem(""); setForm((f) => ({ ...f, [name]: e.target.value })); },
  });

  const save = async (event) => {
    event.preventDefault();
    if (form.password !== form.confirm) return setProblem("The two passwords do not match.");
    setSaving(true);
    const { error } = await supabase.auth.updateUser({ password: form.password });
    setSaving(false);
    if (error) return setProblem(error.message);
    setForm({ password: "", confirm: "" });
    notify(hasPassword ? "Password changed." : "Password set. You can now sign in with your email too.");
  };

  return (
    <form className="panel stack rise" style={{ "--i": 2 }} onSubmit={save}>
      <h2 className="panel-title m-0">{hasPassword ? "Change password" : "Set a password"}</h2>
      <input type="email" autoComplete="username" value={user.email} readOnly hidden />
      <div className="pair">
        <label className="field"><span>New password</span>
          <input className="form-control" placeholder="At least 6 characters" {...field("password")} /></label>
        <label className="field"><span>Confirm new password</span>
          <input className="form-control" {...field("confirm")} /></label>
      </div>
      {problem && <p className="note bad" role="alert">{problem}</p>}
      <button className="btn btn-cs justify-self-end" disabled={saving || !form.password || !form.confirm}>
        {saving ? "Saving…" : hasPassword ? "Change password" : "Set password"}
      </button>
    </form>
  );
}
