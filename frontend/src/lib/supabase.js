import { createClient } from "@supabase/supabase-js";

const url = import.meta.env.VITE_SUPABASE_URL;
const key = import.meta.env.VITE_SUPABASE_ANON_KEY || import.meta.env.VITE_SUPABASE_KEY;

export const missingSettings = [
  !url && "VITE_SUPABASE_URL",
  !key && "VITE_SUPABASE_ANON_KEY",
].filter(Boolean);

// One client for the whole app, so there is a single login session.
export const supabase = missingSettings.length ? null : createClient(url, key);
