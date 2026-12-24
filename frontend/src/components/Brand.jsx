import { Link } from "react-router-dom";

export default function Brand({ to = "/" }) {
  return (
    <Link to={to} className="brand" aria-label="Recallo home">
      <img src="/favicon.png" alt="" />
      <span>Recallo</span>
    </Link>
  );
}
