import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <div className="d-flex flex-column justify-content-center align-items-center vh-100 text-white text-center p-3">
      <h1 className="grad_text">Page not found</h1>
      <p>There is nothing at this address.</p>
      <Link to="/" className="btn btn-cs">Go to the home page</Link>
    </div>
  );
}
