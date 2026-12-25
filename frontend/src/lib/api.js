import { supabase } from "./supabase";

export const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:5000").replace(/\/$/, "");

/** Call the backend. The login token is added for signed-in users, from `client`, which the admin panel replaces. */
export async function api(path, { method = "GET", body, form, signal, client = supabase } = {}) {
  const headers = {};
  const { data } = await client.auth.getSession();
  if (data.session) headers.Authorization = `Bearer ${data.session.access_token}`;
  if (body !== undefined) headers["Content-Type"] = "application/json";

  let response;
  try {
    response = await fetch(`${API_URL}/api${path}`, {
      method,
      headers,
      signal,
      body: form ?? (body !== undefined ? JSON.stringify(body) : undefined),
    });
  } catch (error) {
    if (error.name === "AbortError") throw error;
    throw new Error("Could not reach Recallo. Check your connection and try again. The server may take a minute to wake up.");
  }

  const result = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(result?.error || "Something went wrong. Please try again.");
    error.status = response.status;
    error.retryAfter = result?.retry_after;
    throw error;
  }
  return result;
}

export function uploadPdf(path, file) {
  const form = new FormData();
  form.append("file", file);
  return api(path, { method: "POST", form });
}

export const MAX_UPLOAD_BYTES = 5 * 1024 * 1024;
// Every type is turned into Markdown on the server before any AI reads it.
export const UPLOAD_TYPES = [".pdf", ".docx", ".txt", ".md"];
