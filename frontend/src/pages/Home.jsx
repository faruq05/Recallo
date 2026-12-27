import { useEffect } from "react";
import { Link, useLocation } from "react-router-dom";
import { ArrowRight, BookOpenCheck, BrainCircuit, ChartSpline, GalleryHorizontalEnd, Gauge, MessagesSquare, Network } from "lucide-react";
import AboutSection from "../components/AboutSection";
import Demo from "../components/Demo";
import Footer from "../components/Footer";
import Header from "../components/Header";
import HomeOrb from "../components/HomeOrb";
import banner from "../assets/recallo_banner.webp";

const STEPS = [
  ["Upload a PDF", "Lecture slides or a chapter, up to 5 MB."],
  ["Read the topics", "Each one comes with a short summary."],
  ["Take the exam", "10 questions, 10 minutes, instant marks."],
  ["Come back on time", "Recallo picks the day of your next review."],
];

const FEATURES = [
  [MessagesSquare, "AI-powered study chat", "Ask anything, anytime. Switch to Doc mode to ask about your own PDFs.", true],
  [Network, "Interactive mind maps", "Turn a goal or a PDF into a study plan you can explore and tick off.", true],
  [BookOpenCheck, "Tailored practice exams", "Questions built from your material, including ones you missed last time."],
  [GalleryHorizontalEnd, "Smart flashcards and answer review", "See why each answer was right or wrong, then drill it."],
  [BrainCircuit, "Spaced repetition", "Reviews spread out as you improve, so what you learn stays."],
  [Gauge, "Study metrics dashboard", "Streaks, recent activity, weak spots and strong topics in one place.", true],
  [ChartSpline, "Graph-based performance insights", "Watch your marks move from one exam to the next.", true],
];

export default function Home() {
  const { hash } = useLocation();
  useEffect(() => { if (hash) document.getElementById(hash.slice(1))?.scrollIntoView(); }, [hash]);

  return (
    <div className="site home">
      <HomeOrb />
      <Header />
      <main>
        <section className="hero">
          <div className="site-wide hero-grid">
            <div className="hero-copy rise">
              <h1 className="display">Turn dense PDFs into <span className="grad_text">things you remember</span></h1>
              <p>Recallo is your AI study partner. It breaks your notes into topics, tests you on them, and brings each one back right before you’d forget it.</p>
              <div className="row-flex wrap">
                <Link to="/chat" className="btn btn-cs btn-lg">Go to Recallo <ArrowRight size={18} /></Link>
                <Link to="/signin?view=sign_up" className="btn btn-ghost btn-lg">Sign up today</Link>
              </div>
              <p className="small">Free to use. You can chat before you sign up.</p>
            </div>
            <Demo />
          </div>
        </section>

        <section className="site-wide" aria-label="How it works">
          <ol className="steps">
            {STEPS.map(([title, text]) => <li key={title}><h3>{title}</h3><p>{text}</p></li>)}
          </ol>
        </section>

        <section className="site-wide section" id="about">
          <div className="about-flex">
            <div className="about-copy">
              <AboutSection />
              <p>
                Leveraging advanced spaced repetition and adaptive memory techniques, Recallo helps students and lifelong learners
                identify <strong className="accent">what topics they struggle with</strong> and provides personalized, interactive
                reminders whether through quizzes, visuals, or bite sized notes. Say goodbye to cramming and guesswork. Recallo makes
                your study sessions smarter, more focused, and less stressful by ensuring you{" "}
                <strong className="accent">review the right material at the right time.</strong>
              </p>
            </div>
            <div className="about-media">
              <img src={banner} alt="Recallo running on a phone" width="4200" height="3150" loading="lazy" />
            </div>
          </div>
        </section>

        <section className="site-wide" id="features" style={{ paddingBottom: "5rem" }}>
          <div className="section section-head" style={{ paddingBottom: 0 }}>
            <h2>One study loop, start to finish</h2>
            <p>Tools designed to personalize, analyze, and optimize your learning journey.</p>
          </div>
          <div className="bento">
            {FEATURES.map(([Icon, title, text, wide]) => (
              <article key={title} className={`panel lift ${wide ? "wide" : ""}`}>
                <span className="icon-tile"><Icon size={23} /></span><h3>{title}</h3><p>{text}</p>
              </article>
            ))}
          </div>
          <Link to="/features" className="btn btn-ghost mt-4">See all features <ArrowRight size={17} /></Link>
        </section>
      </main>
      <Footer />
    </div>
  );
}
