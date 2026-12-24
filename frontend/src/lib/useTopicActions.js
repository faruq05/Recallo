import { read } from "./data";
import { supabase } from "./supabase";
import { useFeedback } from "../context/FeedbackContext";

/** Rename, archive and delete a topic. Each returns true when it worked. */
export function useTopicActions() {
  const { notify, confirm } = useFeedback();

  const run = async (query) => {
    try {
      await read(query);
      return true;
    } catch (error) {
      notify(error.message, "danger");
      return false;
    }
  };

  return {
    rename: (topic, title) => run(supabase.from("topics").update({ title }).eq("topic_id", topic.topic_id)),
    archive: async (column, value, question) =>
      (await confirm(question, "Archive"))
      && run(supabase.from("topics").update({ archive_status: "archived" }).eq(column, value)),
    remove: async (topic) =>
      (await confirm(`Delete the topic "${topic.title}" and its exam history?`))
      && run(supabase.from("topics").delete().eq("topic_id", topic.topic_id)),
  };
}
