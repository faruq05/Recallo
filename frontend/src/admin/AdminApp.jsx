import { useCallback, useEffect, useState } from "react";
import { Navigate, Route, Routes } from "react-router-dom";
import Spinner from "../components/Spinner";
import EmptyState from "../components/EmptyState";
import { CloudOff } from "lucide-react";
import { AdminProvider, adminApi, client, signOut } from "./session";
import { ChoosePassword, Setup, SignIn } from "./Entrance";
import AdminLayout from "./AdminLayout";
import Activity from "./pages/Activity";
import Keys from "./pages/Keys";
import Members from "./pages/Members";
import Models from "./pages/Models";
import Overview from "./pages/Overview";
import Providers from "./pages/Providers";
import Settings from "./pages/Settings";
import Students from "./pages/Students";
import Usage from "./pages/Usage";
import "../styles/public.css";
import "../styles/admin.css";

/** Everything under /admin. It has its own login, separate from the student app. */
export default function AdminApp() {
  const [userId, setUserId] = useState(undefined); // undefined: still checking. null: signed out.
  const [state, setState] = useState({});
  const [refused, setRefused] = useState("");

  useEffect(() => {
    const title = document.title;
    document.title = "Recallo Admin";
    client.auth.getSession().then(({ data }) => setUserId(data.session?.user.id ?? null));
    const { data } = client.auth.onAuthStateChange((_, session) => setUserId(session?.user.id ?? null));
    return () => { document.title = title; data.subscription.unsubscribe(); };
  }, []);

  const load = useCallback(async () => {
    if (userId === undefined) return;
    try {
      if (userId) {
        const me = await adminApi("/me");
        setRefused("");
        setState({ me });
      } else {
        const { needed } = await adminApi("/setup");
        setState({ setup: needed });
      }
    } catch (error) {
      if (error.status === 403) {
        setRefused(error.message);
        await signOut();
      } else if (error.status !== 401) setState({ error });
    }
  }, [userId]);

  useEffect(() => { setState({}); load(); }, [load]);

  if (state.error) {
    return (
      <EmptyState icon={CloudOff} title="The admin panel didn’t load" text={state.error.message}>
        <button type="button" className="btn btn-cs" onClick={load}>Try again</button>
      </EmptyState>
    );
  }
  if (state.setup === true) return <Setup />;
  if (state.setup === false) return <SignIn refused={refused} />;
  if (!state.me) return <Spinner />;
  if (state.me.must_change_password) return <ChoosePassword me={state.me} onDone={load} />;

  return (
    <AdminProvider value={{ me: state.me, reloadMe: load }}>
      <Routes>
        <Route element={<AdminLayout />}>
          <Route index element={<Overview />} />
          <Route path="providers" element={<Providers />} />
          <Route path="keys" element={<Keys />} />
          <Route path="models" element={<Models />} />
          <Route path="usage" element={<Usage />} />
          <Route path="students" element={<Students />} />
          <Route path="members" element={<Members />} />
          <Route path="activity" element={<Activity />} />
          <Route path="settings" element={<Settings />} />
          <Route path="*" element={<Navigate to="/admin" replace />} />
        </Route>
      </Routes>
    </AdminProvider>
  );
}
