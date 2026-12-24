/* eslint-disable react-refresh/only-export-components */
import { createContext, useContext, useEffect, useState } from "react";
import { supabase } from "../lib/supabase";

const AuthContext = createContext(null);

export function AuthProvider({ children }) {
  // undefined means "still checking", null means "signed out".
  const [session, setSession] = useState(undefined);

  useEffect(() => {
    supabase.auth.getSession().then(({ data }) => setSession(data.session));
    const { data } = supabase.auth.onAuthStateChange((_event, next) => setSession(next));
    // Earlier versions stored these by hand.
    localStorage.removeItem("userId");
    localStorage.removeItem("userToken");
    return () => data.subscription.unsubscribe();
  }, []);

  const value = {
    loading: session === undefined,
    user: session?.user ?? null,
    userId: session?.user?.id ?? null,
    signOut: () => supabase.auth.signOut(),
  };
  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
}

export const useAuth = () => useContext(AuthContext);
