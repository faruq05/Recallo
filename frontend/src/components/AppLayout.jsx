import { Suspense, useEffect, useState } from "react";
import { Outlet, useLocation } from "react-router-dom";
import { EqualApproximately } from "lucide-react";
import Sidebar from "./Sidebar";
import History from "./History";
import IconButton from "./IconButton";
import Spinner from "./Spinner";
import { useAuth } from "../context/AuthContext";

const isWide = () => window.matchMedia("(min-width: 768px)").matches;

/** The frame around every app page: sidebar, chat history and the page itself. */
export default function AppLayout() {
  const { user } = useAuth();
  const { pathname } = useLocation();
  const [sidebarOpen, setSidebarOpen] = useState(isWide);
  const [historyOpen, setHistoryOpen] = useState(false);
  const [historyVersion, setHistoryVersion] = useState(0);

  // On phones, close the panels after moving to another page.
  useEffect(() => {
    if (!isWide()) {
      setSidebarOpen(false);
      setHistoryOpen(false);
    }
  }, [pathname]);

  return (
    <div className="chat chat-wrapper d-flex min-vh-100">
      <div className={`sidebar-area ${sidebarOpen ? "open" : "collapsed"}`}>
        <Sidebar
          isOpen={sidebarOpen}
          toggleSidebar={() => {
            setSidebarOpen((v) => !v);
            setHistoryOpen(false);
          }}
          toggleHistory={() => setHistoryOpen((v) => !v)}
          isHistoryOpen={historyOpen}
          isLoggedIn={!!user}
        />
        {user && (
          <History open={historyOpen} onClose={() => setHistoryOpen(false)} version={historyVersion} />
        )}
      </div>

      <main className="chat-content chat_scroll flex-grow-1 position-relative text-white">
        <IconButton label="Open menu" className="menu-toggle d-md-none" onClick={() => setSidebarOpen(true)}>
          <EqualApproximately />
        </IconButton>
        <Suspense fallback={<Spinner />}>
          <Outlet context={{ refreshHistory: () => setHistoryVersion((v) => v + 1) }} />
        </Suspense>
      </main>
    </div>
  );
}
