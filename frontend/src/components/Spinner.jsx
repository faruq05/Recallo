export default function Spinner({ label = "Loading" }) {
  return (
    <div className="loader" role="status">
      <img src="/favicon.png" alt="" />
      <span>{label}…</span>
    </div>
  );
}
