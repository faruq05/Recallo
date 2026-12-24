import { supabase } from "./supabase";

/** Turn a Supabase reply into data, or throw so pages can show the problem. */
export async function read(query) {
  const { data, error } = await query;
  if (error) throw new Error(error.message);
  return data;
}

export const TOPIC_FIELDS = "topic_id, file_id, file_name, title, topic_summary, topic_status, created_at";

export const topicsQuery = (archive) =>
  supabase.from("topics").select(TOPIC_FIELDS).eq("archive_status", archive).order("created_at", { ascending: false });

/** Group by the uploaded file, so two files with the same name stay apart. */
export function byFile(topics) {
  const groups = new Map();
  for (const topic of topics) {
    if (!groups.has(topic.file_id)) groups.set(topic.file_id, { fileId: topic.file_id, fileName: topic.file_name, topics: [] });
    groups.get(topic.file_id).topics.push(topic);
  }
  return [...groups.values()];
}
