import { useState } from "react";
import Loaded from "./Loaded";
import { api } from "../lib/api";
import { useLoad } from "../lib/useLoad";
import { useFeedback } from "../context/FeedbackContext";

// Name, label, placeholder, longest allowed (the server checks the same limits), rows.
const ABOUT = [
  ["role", "Studies or job", "e.g. Third year computer science student", 200, 1],
  ["background", "Background", "What you already know, and where you come from", 600, 3],
  ["projects", "Current projects", "What you are working on now", 600, 3],
  ["goals", "Goals", "What you want to achieve, and by when", 600, 3],
];
const STYLE = [
  ["preferences", "Preferences and interests", "Topics, examples or languages you like", 600, 3],
  ["working_style", "How you work and learn", "e.g. Short sessions at night, examples before theory", 600, 3],
];
const CUSTOM = [
  ["instructions", "Custom instructions", "Anything else Recallo should always do or avoid", 1500, 5],
];
const CHOICES = [
  ["tone", "Tone", [["", "No preference"], ["friendly", "Friendly and encouraging"], ["direct", "Direct, no filler"], ["formal", "Formal and academic"]]],
  ["length", "Answer length", [["", "No preference"], ["short", "Short"], ["detailed", "Detailed, with examples"]]],
];

const load = () => api("/personalisation");

function Field({ field: [name, label, placeholder, max, rows], value, onChange }) {
  const id = `customise-${name}`;
  const props = { id, className: "form-control", value, placeholder, maxLength: max, onChange: (e) => onChange(name, e.target.value) };
  return (
    <div className="wide">
      <label htmlFor={id} className="form-label">{label}</label>
      {rows > 1 ? <textarea rows={rows} {...props} /> : <input type="text" {...props} />}
      {max > 1000 && <span className="small muted">{value.length} / {max}</span>}
    </div>
  );
}

function Form({ saved }) {
  const { notify } = useFeedback();
  const [stored, setStored] = useState(saved);
  const [draft, setDraft] = useState(saved.profile);
  const [busy, setBusy] = useState(false);
  const changed = Object.keys(draft).some((name) => draft[name] !== stored.profile[name]);
  const empty = Object.values(draft).every((value) => !value);

  const send = async (body, done) => {
    setBusy(true);
    try {
      const result = await api("/personalisation", { method: "PUT", body });
      setStored(result);
      // Switching it on or off must not throw away text that is still being typed.
      if (body.profile) setDraft(result.profile);
      notify(done);
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setBusy(false);
    }
  };
  const change = (name, value) => setDraft((now) => ({ ...now, [name]: value }));
  const group = (title, fields) => (
    <fieldset className="customise-group">
      <legend>{title}</legend>
      {fields.map((field) => <Field key={field[0]} field={field} value={draft[field[0]]} onChange={change} />)}
    </fieldset>
  );

  return (
    <form onSubmit={(e) => { e.preventDefault(); send({ profile: draft }, "Saved. Recallo will use this from your next message."); }}>
      <div className="setting mt-3 mb-3">
        <span id="customise-enabled" className="small">Use this in chat, document answers and mind maps</span>
        <span className="switch">
          <input type="checkbox" role="switch" aria-labelledby="customise-enabled" checked={stored.enabled} disabled={busy}
            onChange={(e) => send({ enabled: e.target.checked }, e.target.checked ? "Customise Recall is on." : "Customise Recall is off.")} />
          <span />
        </span>
      </div>
      {group("About you", ABOUT)}
      {group("How you like to work", STYLE)}
      <fieldset className="customise-group">
        <legend>How Recallo should answer</legend>
        {CHOICES.map(([name, label, options]) => (
          <div key={name}>
            <label htmlFor={`customise-${name}`} className="form-label">{label}</label>
            <select id={`customise-${name}`} className="form-select" value={draft[name]} onChange={(e) => change(name, e.target.value)}>
              {options.map(([value, text]) => <option key={value} value={value}>{text}</option>)}
            </select>
          </div>
        ))}
        {CUSTOM.map((field) => <Field key={field[0]} field={field} value={draft[field[0]]} onChange={change} />)}
      </fieldset>
      <p className="small muted mb-2">This is sent to the AI with your messages, so leave out passwords and anything you want kept private.</p>
      <div className="row-flex wrap">
        <button type="submit" className="btn btn-cs" disabled={busy || !changed}>{busy ? "Saving..." : "Save"}</button>
        <button type="button" className="btn btn-ghost" disabled={busy || empty}
          onClick={() => setDraft(Object.fromEntries(Object.keys(draft).map((name) => [name, ""])))}>Clear all fields</button>
        {changed && <span className="small muted">Not saved yet</span>}
      </div>
    </form>
  );
}

/** What the student wants Recallo to know about them, kept across conversations. */
export default function Customise() {
  const state = useLoad(load);
  return (
    <section className="panel" id="customise">
      <h2 className="panel-title">Customise Recall</h2>
      <p className="muted">Tell Recallo about yourself once, and it shapes its answers around you in every conversation.</p>
      <Loaded state={state} label="Loading your profile" cards={1}>
        {(saved) => <Form saved={saved} />}
      </Loaded>
    </section>
  );
}
