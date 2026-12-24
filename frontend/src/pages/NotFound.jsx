import { Link } from "react-router-dom";
import Header from "../components/Header";

export default function NotFound() {
  return (
    <div className="site lost">
      <Header />
      <main className="lost-body">
        <p className="lost-code" aria-hidden="true">4<img src="/favicon.png" alt="" />4</p>
        <h1>This study page wandered off</h1>
        <p className="muted">There is nothing at this address. Head back and keep the streak alive.</p>
        <div className="row-flex wrap" style={{ justifyContent: "center" }}>
          <Link to="/chat" className="btn btn-cs">Open Recallo</Link>
          <Link to="/" className="btn btn-ghost">Go to the home page</Link>
        </div>
      </main>
    </div>
  );
}
