import { useState } from "react";
import { Link } from "react-router-dom";
import { ArrowLeft, ShieldCheck } from "lucide-react";
import Brand from "../components/Brand";
import ThemeToggle from "../components/ThemeToggle";
import { Password } from "./parts";
import { adminApi, client, signOut } from "./session";

/** The card every step before the panel is shown on. `onSubmit` may throw; its message is shown. */
function Card({ title, text, action, onSubmit, children, foot }) {
  const [busy, setBusy] = useState(false);
  const [problem, setProblem] = useState("");
  const submit = async (event) => {
    event.preventDefault();
    setBusy(true);
    setProblem("");
    try {
      await onSubmit();
    } catch (error) {
      setProblem(error.message);
    }
    setBusy(false);
  };
  return (
    <main className="signin">
      <div className="signin-card panel pop">
        <div className="row-flex between"><span className="row-flex"><Brand /><span className="chip gold">Admin</span></span><ThemeToggle /></div>
        <div><h1>{title}</h1><p className="muted mt-1">{text}</p></div>
        <form className="stack" onSubmit={submit}>
          {children}
          {problem && <p className="note bad" role="alert">{problem}</p>}
          <button className="btn btn-cs btn-lg" disabled={busy}><ShieldCheck size={19} />{busy ? "One moment…" : action}</button>
        </form>
        {foot}
      </div>
    </main>
  );
}

const BackToApp = () => <p className="text-center small muted">Not an admin? <Link to="/" className="text-link"><ArrowLeft size={15} />Back to Recallo</Link></p>;

const Text = ({ label, value, onChange, ...props }) => (
  <label className="field"><span>{label}</span>
    <input className="form-control" value={value} onChange={(e) => onChange(e.target.value)} required {...props} /></label>
);

async function login(email, password) {
  const { error } = await client.auth.signInWithPassword({ email, password });
  if (error) throw new Error(error.message === "User is banned" ? "This admin account is deactivated." : error.message);
}

export function SignIn({ refused }) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  return (
    <Card title="Administrator sign in" text="Only for members of the Recallo admin team." action="Login as Admin"
      onSubmit={() => login(email.trim(), password)} foot={<BackToApp />}>
      {refused && <p className="note bad" role="alert">{refused}</p>}
      <Text label="Email" type="email" autoComplete="username" value={email} onChange={setEmail} />
      <Password label="Password" autoComplete="current-password" value={password} onChange={setPassword} />
      <p className="small muted">Forgot it? The Master Admin can set a new one for you, or you can <Link to="/signin?view=forgot" className="text-link">get a reset link by email</Link>.</p>
    </Card>
  );
}

const useNewPassword = () => {
  const [password, setPassword] = useState("");
  const [confirm, setConfirm] = useState("");
  const check = () => { if (password !== confirm) throw new Error("The two passwords do not match."); };
  const fields = (
    <>
      <Password label="New password" autoComplete="new-password" minLength={10} placeholder="At least 10 characters" value={password} onChange={setPassword} />
      <Password label="Confirm new password" autoComplete="new-password" minLength={10} value={confirm} onChange={setConfirm} />
    </>
  );
  return { password, check, fields };
};

export function Setup() {
  const [form, setForm] = useState({ code: "", name: "", email: "" });
  const set = (key) => (value) => setForm((f) => ({ ...f, [key]: value }));
  const { password, check, fields } = useNewPassword();
  const submit = async () => {
    check();
    const email = form.email.trim();
    await adminApi("/setup", { method: "POST", body: { ...form, email, password } });
    await login(email, password); // the new login opens the panel
  };
  return (
    <Card title="Set up the admin panel" text="This creates the Master Admin, who has full access and can add everyone else. It can be done only once."
      action="Create Master Admin" onSubmit={submit} foot={<BackToApp />}>
      <Password label="Setup code" autoComplete="off" placeholder="ADMIN_SETUP_CODE from the server" value={form.code} onChange={set("code")} />
      <Text label="Your name" autoComplete="name" maxLength={80} value={form.name} onChange={set("name")} />
      <Text label="Admin email" type="email" autoComplete="username" placeholder="Not one you use as a student" value={form.email} onChange={set("email")} />
      {fields}
    </Card>
  );
}

export function ChoosePassword({ me, onDone }) {
  const [current, setCurrent] = useState("");
  const { password, check, fields } = useNewPassword();
  const submit = async () => {
    check();
    await adminApi("/me/password", { method: "POST", body: { current, password } });
    onDone();
  };
  return (
    <Card title={`Welcome, ${me.name.split(" ")[0]}`} text="Your password was set by the Master Admin. Choose your own to continue." action="Save and continue" onSubmit={submit}
      foot={<p className="text-center"><button type="button" className="text-link" onClick={signOut}>Sign out</button></p>}>
      <input type="email" autoComplete="username" value={me.email} readOnly hidden />
      <Password label="Password you were given" autoComplete="current-password" value={current} onChange={setCurrent} />
      {fields}
    </Card>
  );
}
