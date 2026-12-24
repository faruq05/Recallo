import { useEffect, useState } from "react";
import Spinner from "../components/Spinner";
import { api } from "../lib/api";
import { useFeedback } from "../context/FeedbackContext";

const OPTIONS = [
  ["email_results", "Result emails", "Receive an email with your score after each exam"],
  ["daily_reminders", "Review reminders", "A daily email listing the topics that are due for review"],
];

export default function Settings() {
  const { notify } = useFeedback();
  const [settings, setSettings] = useState(null);

  useEffect(() => {
    api("/settings").then(setSettings).catch((error) => notify(error.message, "danger"));
  }, [notify]);

  const toggle = async (name, value) => {
    const before = settings;
    setSettings({ ...settings, [name]: value });
    try {
      await api("/settings", { method: "PUT", body: { [name]: value } });
      notify("Settings saved.");
    } catch (error) {
      setSettings(before);
      notify(error.message, "danger");
    }
  };

  return (
    <div className="page">
      <h2 className="grad_text text-center mb-4">Notification Settings</h2>
      {!settings ? <Spinner /> : (
        <div className="container" style={{ maxWidth: 700 }}>
          {!settings.email_available && (
            <p className="alert alert-warning">Email is not set up on this server yet, so nothing is sent for now.</p>
          )}
          {OPTIONS.map(([name, title, text]) => (
            <div className="card p-3 mb-3 bg-dark text-white" key={name}>
              <div className="d-flex justify-content-between align-items-center gap-3">
                <div>
                  <h5 id={`${name}-label`}>{title}</h5>
                  <p className="mb-0">{text}</p>
                </div>
                <label className="toggle-switch flex-shrink-0">
                  <input type="checkbox" aria-labelledby={`${name}-label`} checked={settings[name]}
                    onChange={(e) => toggle(name, e.target.checked)} />
                  <span className="slider"></span>
                </label>
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
