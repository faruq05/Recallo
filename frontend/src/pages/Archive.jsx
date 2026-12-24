import { useState } from "react";
import { Link } from "react-router-dom";
import { FileText, FolderArchive, PackageOpen, Search, Trash2 } from "lucide-react";
import EmptyState from "../components/EmptyState";
import Loaded from "../components/Loaded";
import { byFile, read, topicsQuery } from "../lib/data";
import { formatDay, plural } from "../lib/study";
import { supabase } from "../lib/supabase";
import { useLoad } from "../lib/useLoad";
import { useFeedback } from "../context/FeedbackContext";

const loadArchive = () => read(topicsQuery("archived"));

export default function Archive() {
  const { notify, confirm } = useFeedback();
  const state = useLoad(loadArchive);
  const [search, setSearch] = useState("");

  const run = async (query, done) => {
    try {
      await read(query);
      notify(done);
      await state.reload();
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  const restore = (column, value) =>
    run(supabase.from("topics").update({ archive_status: "not_archived" }).eq("archive_status", "archived").eq(column, value), "Moved back to Topics.");

  const remove = async (group) => {
    if (!(await confirm(`Permanently delete the archived topics of "${group.fileName}" and their exam history?`))) return;
    await run(supabase.from("topics").delete().eq("file_id", group.fileId).eq("archive_status", "archived"), "Deleted.");
  };

  return (
    <div className="page narrow">
      <header className="page-head">
        <div>
          <h1>Archive</h1>
          <p>Finished topics, kept with their exam history. Restore them whenever you like.</p>
        </div>
        {state.data?.length > 0 && (
          <label className="search">
            <Search size={17} />
            <input type="search" className="form-control" placeholder="Search archive" aria-label="Search archive" value={search} onChange={(e) => setSearch(e.target.value)} />
          </label>
        )}
      </header>
      <Loaded state={state} label="Loading archive" cards={2}>
        {(topics) => {
          if (!topics.length) {
            return (
              <EmptyState icon={FolderArchive} title="Your archive is empty" text="When you’re done with a topic, archive it to keep your list focused.">
                <Link to="/topics" className="btn btn-cs">Go to topics</Link>
              </EmptyState>
            );
          }
          // Search picks whole files, so "Delete" always covers everything it says.
          const groups = byFile(topics).filter((g) => `${g.fileName} ${g.topics.map((t) => t.title).join(" ")}`.toLowerCase().includes(search.toLowerCase()));
          return (
            <div className="stack">
              {groups.length === 0 && <p className="muted">Nothing in the archive matches.</p>}
              {groups.map((group, i) => (
                <section key={group.fileId} className="panel rise" style={{ "--i": Math.min(i, 8) }}>
                  <div className="row-flex wrap between">
                    <div className="row-flex" style={{ gap: ".9rem", flex: "1 1 240px" }}>
                      <span className="icon-tile"><FileText size={21} /></span>
                      <div className="break"><h2 className="panel-title m-0">{group.fileName}</h2><span className="small muted">{plural(group.topics.length, "topic")}</span></div>
                    </div>
                    <div className="row-flex">
                      <button type="button" className="btn btn-sm btn-ghost" onClick={() => restore("file_id", group.fileId)}><PackageOpen size={16} /> Restore all</button>
                      <button type="button" className="btn btn-sm btn-danger" onClick={() => remove(group)}><Trash2 size={16} /> Delete</button>
                    </div>
                  </div>
                  <ul className="rows mt-3">
                    {group.topics.map((topic) => (
                      <li key={topic.topic_id}>
                        <span className="break"><Link to={`/topics/${topic.topic_id}`}>{topic.title}</Link><br /><span className="small muted">Created {formatDay(topic.created_at)}</span></span>
                        <button type="button" className="text-link push small" aria-label={`Restore ${topic.title}`} onClick={() => restore("topic_id", topic.topic_id)}>Restore</button>
                      </li>
                    ))}
                  </ul>
                </section>
              ))}
            </div>
          );
        }}
      </Loaded>
    </div>
  );
}
