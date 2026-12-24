import { useCallback, useEffect, useState } from "react";
import { BookMarked, PackageOpen, PackageSearch, Trash } from "lucide-react";
import Spinner from "../components/Spinner";
import { byFile, read, topicsQuery } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export default function Archive() {
  const { notify, confirm } = useFeedback();
  const [topics, setTopics] = useState(null);

  const load = useCallback(async () => {
    try {
      setTopics(await read(topicsQuery("archived")));
    } catch (error) {
      setTopics([]);
      notify(error.message, "danger");
    }
  }, [notify]);

  useEffect(() => { load(); }, [load]);

  const run = async (query) => {
    try {
      await read(query);
      await load();
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const restore = (column, value) =>
    run(supabase.from("topics").update({ archive_status: "not_archived" }).eq(column, value));

  const remove = async (group) => {
    if (!(await confirm(`Permanently delete the archived topics of "${group.fileName}" and their exam history?`))) return;
    await run(supabase.from("topics").delete().eq("file_id", group.fileId).eq("archive_status", "archived"));
  };

  return (
    <div className="page">
      <h2 className="grad_text text-center mb-4">Archived Topics</h2>
      <div className="container">
        {topics === null ? <Spinner /> : topics.length === 0 ? (
          <div className="no_archive text-center mt-5">
            <BookMarked size={100} strokeWidth={0.5} className="no_arcicon mb-3" />
            <h3>No archived topics found.</h3>
          </div>
        ) : byFile(topics).map((group) => (
          <section key={group.fileId} className="mb-5">
            <div className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3">
              <h4 className="mb-0 text-break"><PackageSearch className="me-2" /> {group.fileName}</h4>
              <div className="arch_grp d-flex gap-2">
                <button type="button" className="btn btn-sm btn-answer" onClick={() => restore("file_id", group.fileId)}>
                  <PackageOpen size={16} /> Unarchive
                </button>
                <button type="button" className="btn btn-sm btn-answer2" onClick={() => remove(group)}>
                  <Trash size={16} /> Delete
                </button>
              </div>
            </div>
            <ul className="list-group">
              {group.topics.map((topic) => (
                <li key={topic.topic_id} className="d-flex justify-content-between align-items-center gap-2 archieve_topic">
                  <p className="mb-0">{topic.title}</p>
                  <button type="button" className="btn btn-sm btn-answer flex-shrink-0" onClick={() => restore("topic_id", topic.topic_id)}>
                    <PackageOpen size={16} /> Unarchive
                  </button>
                </li>
              ))}
            </ul>
          </section>
        ))}
      </div>
    </div>
  );
}
