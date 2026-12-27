import { Moon, Sun } from "lucide-react";
import Customise from "../components/Customise";
import Loaded from "../components/Loaded";
import { api } from "../lib/api";
import { useTheme } from "../lib/theme";
import { useLoad } from "../lib/useLoad";
import { useFeedback } from "../context/FeedbackContext";

const OPTIONS = [
  ["email_results", "Result emails", "Receive an email with your score after each exam."],
  ["daily_reminders", "Review reminders", "A daily email listing the topics that are due for review."],
];
const loadSettings = () => api("/settings");

export default function Settings() {
  const { notify } = useFeedback();
  const { theme, toggle } = useTheme();
  const state = useLoad(loadSettings);

  const change = async (name, value) => {
    const before = state.data;
    state.setData({ ...before, [name]: value });
    try {
      await api("/settings", { method: "PUT", body: { [name]: value } });
      notify("Settings saved.");
    } catch (error) {
      state.setData(before);
      notify(error.message, "danger");
    }
  };

  return (
    <div className="page narrow">
      <header className="page-head"><div><h1>Settings</h1><p>How Recallo looks, how it answers you and when it reaches you.</p></div></header>
      <div className="stack">
        <section className="panel setting">
          <div><h2 className="panel-title">Appearance</h2><p className="muted">Dark for late nights, light for daytime reading. Saved on this device.</p></div>
          <div className="segmented" role="group" aria-label="Theme">
            {[["dark", "Dark", Moon], ["light", "Light", Sun]].map(([value, label, Icon]) => (
              <button key={value} type="button" className={theme === value ? "active" : ""} aria-pressed={theme === value} onClick={() => theme !== value && toggle()}><Icon size={16} />{label}</button>
            ))}
          </div>
        </section>
        <Customise />
        <Loaded state={state} label="Loading settings" cards={1}>
          {(settings) => (
            <section className="panel">
              <h2 className="panel-title">Email notifications</h2>
              {!settings.email_available && <p className="note mb-2">Email is not set up on this server yet, so nothing is sent for now.</p>}
              <ul className="rows">
                {OPTIONS.map(([name, title, text]) => (
                  <li key={name}>
                    <span><strong id={`${name}-label`}>{title}</strong><br /><span className="small muted">{text}</span></span>
                    <span className="switch push">
                      <input type="checkbox" role="switch" aria-labelledby={`${name}-label`} checked={settings[name]} onChange={(e) => change(name, e.target.checked)} />
                      <span />
                    </span>
                  </li>
                ))}
              </ul>
            </section>
          )}
        </Loaded>
      </div>
    </div>
  );
}
