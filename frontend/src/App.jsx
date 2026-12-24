import { lazy, Suspense } from "react";
import { BrowserRouter, Navigate, Routes, Route } from "react-router-dom";
import AppLayout from "./components/AppLayout";
import RequireAuth from "./components/RequireAuth";
import Spinner from "./components/Spinner";
import { AuthProvider } from "./context/AuthContext";
import { FeedbackProvider } from "./context/FeedbackContext";
import { missingSettings } from "./lib/supabase";

const Home = lazy(() => import("./pages/Home"));
const Features = lazy(() => import("./pages/Features"));
const Developers = lazy(() => import("./pages/Developers"));
const Signin = lazy(() => import("./pages/Signin"));
const Chat = lazy(() => import("./pages/Chat"));
const Profile = lazy(() => import("./pages/Profile"));
const Todo = lazy(() => import("./pages/Todo"));
const Topics = lazy(() => import("./pages/Topics"));
const TopicDetail = lazy(() => import("./pages/TopicDetail"));
const Results = lazy(() => import("./pages/Results"));
const Flashcards = lazy(() => import("./pages/Flashcards"));
const FlashcardDeck = lazy(() => import("./pages/FlashcardDeck"));
const Exam = lazy(() => import("./pages/Exam"));
const Progress = lazy(() => import("./pages/Progress"));
const Archive = lazy(() => import("./pages/Archive"));
const StudyMetrics = lazy(() => import("./pages/StudyMetrics"));
const MindMaps = lazy(() => import("./pages/MindMaps"));
const MindMapDetail = lazy(() => import("./pages/MindMapDetail"));
const Calendar = lazy(() => import("./pages/Calendar"));
const Library = lazy(() => import("./pages/Library"));
const Materials = lazy(() => import("./pages/Materials"));
const Research = lazy(() => import("./pages/Research"));
const ResearchContainer = lazy(() => import("./pages/ResearchContainer"));
const ResearchGenerate = lazy(() => import("./pages/ResearchGenerate"));
const ResearchReport = lazy(() => import("./pages/ResearchReport"));
const Settings = lazy(() => import("./pages/Settings"));
const AdminApp = lazy(() => import("./admin/AdminApp"));
const NotFound = lazy(() => import("./pages/NotFound"));

function App() {
  if (missingSettings.length) {
    return (
      <p className="p-4" role="alert">
        Recallo is not configured. Set {missingSettings.join(" and ")} in frontend/.env and rebuild.
      </p>
    );
  }
  return (
    <AuthProvider>
      <FeedbackProvider>
        <BrowserRouter>
          <Suspense fallback={<Spinner />}>
            <Routes>
              <Route path="/" element={<Home />} />
              <Route path="/features" element={<Features />} />
              <Route path="/developers" element={<Developers />} />
              <Route path="/signin" element={<Signin />} />
              <Route path="/admin/*" element={<AdminApp />} />
              <Route path="/dashboard" element={<Navigate to="/studymetrics" replace />} />

              <Route element={<AppLayout />}>
                <Route path="/chat/:conversationId?" element={<Chat />} />
                <Route element={<RequireAuth />}>
                  <Route path="/profile" element={<Profile />} />
                  <Route path="/todo" element={<Todo />} />
                  <Route path="/topics" element={<Topics />} />
                  <Route path="/topics/:topicId" element={<TopicDetail />} />
                  <Route path="/exam" element={<Exam />} />
                  <Route path="/results/:attemptId" element={<Results />} />
                  <Route path="/flashcards" element={<Flashcards />} />
                  <Route path="/flashcards/:attemptId" element={<FlashcardDeck />} />
                  <Route path="/progress" element={<Progress />} />
                  <Route path="/archive" element={<Archive />} />
                  <Route path="/studymetrics" element={<StudyMetrics />} />
                  <Route path="/mindmaps" element={<MindMaps />} />
                  <Route path="/mindmaps/:mapId" element={<MindMapDetail />} />
                  <Route path="/calendar" element={<Calendar />} />
                  <Route path="/library" element={<Library />} />
                  <Route path="/materials/:fileId" element={<Materials />} />
                  <Route path="/research" element={<Research />} />
                  <Route path="/research/:containerId" element={<ResearchContainer />} />
                  <Route path="/research/:containerId/new/:kind" element={<ResearchGenerate />} />
                  <Route path="/research/reports/:reportId" element={<ResearchReport />} />
                  <Route path="/settings" element={<Settings />} />
                </Route>
              </Route>

              <Route path="*" element={<NotFound />} />
            </Routes>
          </Suspense>
        </BrowserRouter>
      </FeedbackProvider>
    </AuthProvider>
  );
}

export default App;
