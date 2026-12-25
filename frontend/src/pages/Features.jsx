import Footer from "../components/Footer";
import Header from "../components/Header";
import RecalloVisual3D from "../components/RecalloVisual3D";
import chat from "../assets/screens/chat.webp";
import document from "../assets/screens/document.webp";
import exam from "../assets/screens/exam.webp";
import flashcards from "../assets/screens/flashcards.webp";
import metrics from "../assets/screens/metrics.webp";
import mindmap from "../assets/screens/mindmap.webp";
import research from "../assets/screens/research.webp";
import results from "../assets/screens/results.webp";
import settings from "../assets/screens/settings.webp";
import todo from "../assets/screens/todo.webp";
import topics from "../assets/screens/topics.webp";

const FEATURES = [
  ["Smart Concept Chat", chat, "Get instant, clear answers to your study questions, in simple, educational explanations. Every chat is saved: search past conversations, rename them, delete them, or continue exactly where you left off."],
  ["Document Mode", document, "Upload your study materials and ask about them. From summarizing long PDFs to answering questions based on your files, it’s like having a personal study assistant. You can add several documents and choose which one to ask."],
  ["Mind Maps", mindmap, "Describe your goal, add a PDF, or both. Recallo draws a study plan you can drag, zoom and fold. Tick off steps as you go, and ask about any one of them."],
  ["Smart Topic Generation from Documents", topics, "Upload a PDF and Recallo pulls out the key topics, each with a summary, an exam and its latest score. Archive a topic when you’re done with it to stay focused."],
  ["Smart Exams & Mastery Tracking", exam, "10 multiple choice questions in 10 minutes, written from each topic. Take as many exams as you like. Each pass spaces the next review further out, so you retake them exactly when it helps."],
  ["Progress & Performance Insights", results, "After each exam, see your score and an explanation for every answer. Graphs show how your marks move from one attempt to the next."],
  ["Flashcards from Your Mistakes", flashcards, "Every exam becomes a deck, starting with what you missed. Flip through the core concept, the theory behind it, and the mistake to avoid."],
  ["Research Workspace", research, "Keep the papers of one project together and work on them with AI: analyze a paper, build a literature review matrix, find research gaps and plan a methodology. Answers cite the page they come from, and you can export your reports."],
  ["Study Metrics", metrics, "Exam streaks, strong and weak topics, and upcoming reviews. Spaced repetition schedules your next review automatically to keep your memory fresh."],
  ["Taskboard with Drag & Drop Simplicity", todo, "Organize your study goals on a board. Drag tasks between lists, add details, and set a due date and time for each one."],
  ["Smart Email Notifications", settings, "Get an email with your score and next review date after an exam, and a daily reminder when topics are due. Turn either one off whenever you like."],
];

export default function Features() {
  return (
    <div className="site">
      <Header />
      <main className="site-wide">
        <div className="page-hero rise">
          <RecalloVisual3D />
          <h1 className="display">Everything from first upload <span className="grad_text">to exam day</span></h1>
          <p>Your PDFs, chats, mind maps, exams and reviews, all in one study loop.</p>
        </div>
        <div style={{ paddingBottom: "3rem" }}>
          {FEATURES.map(([title, image, text]) => (
            <section className="feature-row" key={title}>
              <div><h2>{title}</h2><p>{text}</p></div>
              <img src={image} alt={`The ${title} screen in Recallo`} width="1280" height="800" loading="lazy" />
            </section>
          ))}
        </div>
      </main>
      <Footer />
    </div>
  );
}
