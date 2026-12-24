import { createClient } from "@supabase/supabase-js";

const url = import.meta.env.VITE_SUPABASE_URL;
const key = import.meta.env.VITE_SUPABASE_ANON_KEY || import.meta.env.VITE_SUPABASE_KEY;

export const missingSettings = [
  !url && "VITE_SUPABASE_URL",
  !key && "VITE_SUPABASE_ANON_KEY",
].filter(Boolean);

// One client for the whole app, so there is a single login session.
// An expired or already used email link comes back as an error in the address. Read it before
// the client clears it.
export const linkError = new URLSearchParams(window.location.hash.slice(1)).get("error_code")
  ? "That email link has expired or was already used. Enter your email to get a new one." : "";

export const supabase = missingSettings.length ? null : createClient(url, key);

/** The admin panel keeps a login of its own, so it never signs anyone in or out of the student app. */
export const createAdminClient = () => createClient(url, key, { auth: { storageKey: "recallo-admin", detectSessionInUrl: false } });
