import { Link } from "react-router-dom";
import { ArrowRight } from "lucide-react";
import Brand from "./Brand";

export default function Footer() {
  return (
    <>
      <section className="site-wide" style={{ paddingBottom: "4rem" }}>
        <div className="cta">
          <div>
            <h2>Your next exam starts here</h2>
            <p>Bring one PDF. Leave knowing what you know.</p>
          </div>
          <Link to="/chat" className="btn btn-lg">Go to Recallo <ArrowRight size={18} /></Link>
        </div>
      </section>
      <footer className="site-footer">
        <div className="site-wide">
          <Brand />
          <nav aria-label="Footer">
            <Link to="/features">Features</Link>
            <Link to="/developers">Developers</Link>
            <a href="mailto:recallo.ai@gmail.com">recallo.ai@gmail.com</a>
          </nav>
          <p className="small">&copy; {new Date().getFullYear()} Recallo. All rights reserved.</p>
        </div>
      </footer>
    </>
  );
}
