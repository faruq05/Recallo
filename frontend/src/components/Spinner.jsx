export default function Spinner({ label = "Loading" }) {
  return (
    <div className="text-center text-white my-5">
      <div className="spinner-border" role="status">
        <span className="visually-hidden">{label}</span>
      </div>
    </div>
  );
}
