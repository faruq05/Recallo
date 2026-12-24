import { useState } from "react";
import { Link } from "react-router-dom";
import { ChevronDown, ShieldCheck } from "lucide-react";
import Footer from "../components/Footer";
import Header from "../components/Header";
import RecalloVisual3D from "../components/RecalloVisual3D";
import sir from "../assets/NLH_sir.webp";
import faruq from "../assets/faruq.webp";
import galib from "../assets/galib.webp";
import ziad from "../assets/ziad.webp";

const TEAM = [
  {
    name: "Wahidul Islam Ziad", photo: ziad, email: "wahidul.islam.ziad@gmail.com", id: "2231985642",
    work: [
      "Upload PDF Backend Logic",
      "Ask Route: Summary Generation, Practice Question Generation, Answer Questions from PDF",
      "Topic Generation Backend Logic: Chunking + Clustering",
      "Question Generation + Matching Answer Backend Logic",
      "Spaced Repetition Model Training",
      "Spaced Repetition Date Generation",
      "Automatic Weak Topic Update Based on Spaced Repetition Dates",
      "Flashcard Generation Backend Logic",
      "Instant Email Notification After Exam",
    ],
  },
  {
    name: "Abdur Rahman Galib", photo: galib, email: "abdur.galib@northsouth.edu", id: "2231208642",
    work: [
      "Notification Scheduler",
      "Settings",
      "Progress Page with Mark History",
      "Chat History Feature",
      "User-Based Profile",
      "Responsiveness",
      "Authentication System",
      "Sign-Up System",
      "Initial Database",
    ],
  },
  {
    name: "Omor Faruq", photo: faruq, email: "mohammed.faruq@northsouth.edu", id: "2231568642",
    work: [
      "Overall Design and Page Structure for Recallo",
      "Chat Interface Integration",
      "Buffer Memory System for Persistent AI Context",
      "Trello-Style To-Do List for Study Management",
      "Topic Page Implementation with Dynamic Rendering",
      "Topic Summary Generation and Display",
      "Exam Page with Questions Fetched from the Database",
      "Submit Answer Functionality and Result Handling",
      "Study Metrics with Key Performance Features",
      "Graphical Analysis for Study Metrics and Progress",
      "Progress Page with Detailed Answer Analysis",
    ],
  },
];

function Developer({ name, photo, email, id, work }) {
  const [open, setOpen] = useState(false);
  return (
    <article className="panel dev">
      <img src={photo} alt={name} width="4800" height="3600" loading="lazy" />
      <h3>{name}</h3>
      <a href={`mailto:${email}`} className="accent break">{email}</a>
      <p className="small muted">ID: {id}</p>
      <button type="button" className={`accordion-toggle ${open ? "open" : ""}`} aria-expanded={open} onClick={() => setOpen((v) => !v)}>
        What {name.split(" ").at(-1)} built <ChevronDown size={18} />
      </button>
      {open && <ul className="pop">{work.map((item) => <li key={item}>{item}</li>)}</ul>}
    </article>
  );
}

export default function Developers() {
  return (
    <div className="site">
      <Header />
      <main>
        <div className="site-wide page-hero rise">
          <RecalloVisual3D />
          <h1 className="display">Meet the <span className="grad_text">team</span></h1>
          <p>Recallo began as a CSE299 Junior Design project by Teapot 410.</p>
        </div>

        <section className="site-wide section">
          <div className="devs">{TEAM.map((person) => <Developer key={person.id} {...person} />)}</div>
        </section>

        <section className="site-wide" style={{ paddingBottom: "5rem" }}>
          <div className="mentor">
            <div>
              <h2>Course Instructor: Mr. Nabil Bin Hannan (NLH)</h2>
              <p className="muted">CSE299 Junior Design, Section 14<br /><a href="mailto:nabil.hannan@northsouth.edu" className="accent">nabil.hannan@northsouth.edu</a></p>
              <p className="reading">
                A special thanks to our respected course instructor for the continuous support, valuable feedback, and motivation
                throughout the development of Recallo. Your guidance shaped our vision and inspired us to create something
                meaningful. This project wouldn’t be possible without your encouragement.
              </p>
            </div>
            <img src={sir} alt="Mr. Nabil Bin Hannan" width="4800" height="3600" loading="lazy" />
          </div>
        </section>

        <section className="site-wide" style={{ paddingBottom: "4rem" }}>
          <div className="panel admin-door">
            <span className="icon-tile"><ShieldCheck size={24} /></span>
            <div>
              <h2>Are you the admin?</h2>
              <p className="muted">Manage AI providers, limits and students in the admin panel.</p>
            </div>
            <Link to="/admin" className="btn btn-ghost">Login as Admin</Link>
          </div>
        </section>
      </main>
      <Footer />
    </div>
  );
}
