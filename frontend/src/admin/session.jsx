/* eslint-disable react-refresh/only-export-components */
import { createContext, useCallback, useContext, useEffect, useRef, useState } from "react";
import { api } from "../lib/api";
import { createAdminClient } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export const client = createAdminClient();

/** Call the admin API. A login that has ended goes back to the sign-in screen. */
export async function adminApi(path, options) {
  try {
    return await api(`/admin${path}`, { ...options, client });
  } catch (error) {
    if (error.status === 401) await client.auth.signOut({ scope: "local" });
    throw error;
  }
}

export const signOut = () => client.auth.signOut({ scope: "local" });

const AdminContext = createContext(null);
export const AdminProvider = AdminContext.Provider;
/** The signed-in admin: `me`, what they may change (`me.can`), and `reloadMe`. */
export const useAdmin = () => useContext(AdminContext);

/** Runs a change, says what happened, and keeps buttons disabled meanwhile. Resolves to undefined on failure. */
export function useAction(reload) {
  const { notify } = useFeedback();
  const [busy, setBusy] = useState(false);
  const run = useCallback(async (path, options, done) => {
    setBusy(true);
    try {
      const result = await adminApi(path, options);
      if (done) notify(done);
      await reload?.();
      return result ?? {};
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setBusy(false);
    }
  }, [notify, reload]);
  return { busy, run };
}

/** Reload now and then while the page is visible. */
export function useRefresh(reload, seconds = 30) {
  const latest = useRef(reload);
  useEffect(() => { latest.current = reload; }, [reload]);
  useEffect(() => {
    const timer = setInterval(() => { if (!document.hidden) latest.current(); }, seconds * 1000);
    return () => clearInterval(timer);
  }, [seconds]);
}

/** A value that follows `value` once typing pauses. */
export function useSettled(value, wait = 300) {
  const [settled, setSettled] = useState(value);
  useEffect(() => {
    const timer = setTimeout(() => setSettled(value), wait);
    return () => clearTimeout(timer);
  }, [value, wait]);
  return settled;
}
