import { CloudOff } from "lucide-react";
import EmptyState from "./EmptyState";

/** Shows placeholders while `state` (from useLoad) loads, a retry on failure, and then the page. */
export default function Loaded({ state, label = "Loading", cards = 3, children }) {
  if (state.data !== null) return children(state.data);
  if (state.error) {
    return (
      <EmptyState icon={CloudOff} title="This didn’t load" text={state.error.message}>
        <button type="button" className="btn btn-cs" onClick={state.reload}>Try again</button>
      </EmptyState>
    );
  }
  return (
    <div className="card-grid" role="status" aria-label={label}>
      {Array.from({ length: cards }, (_, i) => <div key={i} className="skeleton" style={{ height: 210 }} />)}
    </div>
  );
}
