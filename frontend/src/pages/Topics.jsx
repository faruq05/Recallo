import { useCallback, useEffect, useState } from "react";
import { useNavigate } from "react-router-dom";
import { FolderArchive, PackageSearch } from "lucide-react";
import FileUpload from "../components/FileUpload";
import IconButton from "../components/IconButton";
import Spinner from "../components/Spinner";
import TopicCard from "../components/TopicCard";
import { api, uploadPdf } from "../lib/api";
import { byFile, read, topicsQuery } from "../lib/data";
import { supabase } from "../lib/supabase";
import { useFeedback } from "../context/FeedbackContext";

export default function Topics() {
  const navigate = useNavigate();
  const { notify, confirm } = useFeedback();
  const [topics, setTopics] = useState(null);
  const [uploading, setUploading] = useState(false);

  const load = useCallback(async () => {
    try {
      // Mark overdue topics first. The list still loads if this fails.
      await api("/reviews/refresh", { method: "POST" }).catch(() => {});
      setTopics(await read(topicsQuery("not_archived")));
    } catch (error) {
      setTopics([]);
      notify(error.message, "danger");
    }
  }, [notify]);

  useEffect(() => { load(); }, [load]);

  const upload = async (file) => {
    setUploading(true);
    try {
      const result = await uploadPdf("/topics", file);
      notify(result.message);
      await load();
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setUploading(false);
    }
  };

  const archive = async (column, value, question) => {
    if (!(await confirm(question, "Archive"))) return;
    try {
      await read(supabase.from("topics").update({ archive_status: "archived" }).eq(column, value));
      await load();
    } catch (error) {
      notify(error.message, "danger");
    }
  };

  return (
    <div className="page">
      <h2 className="grad_text text-center mb-4">Upload Your PDF</h2>
      <div className="row justify-content-center mb-4">
        <div className="col-xl-6 col-md-8">
          <div className="text-center border border-secondary rounded p-5 bg-secondary bg-opacity-25">
            {uploading ? (
              <div role="status">
                <div className="spinner-border mb-3" />
                <p className="lead mb-0">Creating topics. This can take a minute.</p>
              </div>
            ) : (
              <>
                <FileUpload onFile={upload} />
                <p className="lead mt-3 mb-0">Upload a PDF (up to 5 MB) to generate topics</p>
              </>
            )}
          </div>
        </div>
      </div>

      <div className="container">
        {topics === null ? <Spinner label="Loading topics" /> : topics.length === 0 ? (
          <p className="text-center text-white-50">No topics found. Upload a file to get started!</p>
        ) : byFile(topics).map((group) => (
          <section className="mt-4" key={group.fileId}>
            <div className="d-flex justify-content-between align-items-center gap-2 mb-3">
              <h4 className="mb-0 text-break"><PackageSearch className="me-2" />{group.fileName}</h4>
              <button type="button" className="btn btn-sm btn-answer flex-shrink-0"
                onClick={() => archive("file_id", group.fileId, `Archive all topics under "${group.fileName}"?`)}>
                <FolderArchive size={16} /> Archive Module
              </button>
            </div>
            <div className="row g-3">
              {group.topics.map((topic) => (
                <div className="col-sm-6 col-xl-4" key={topic.topic_id}>
                  <TopicCard
                    topic={topic}
                    badge={topic.topic_status}
                    date={new Date(topic.created_at).toLocaleDateString()}
                    onRenamed={(id, title) => setTopics((list) => list.map((t) => (t.topic_id === id ? { ...t, title } : t)))}
                    onDeleted={(id) => setTopics((list) => list.filter((t) => t.topic_id !== id))}
                  >
                    <div className="d-flex justify-content-between align-items-center">
                      <button type="button" className="btn btn-sm btn-cs"
                        onClick={() => navigate(`/exam?topic=${topic.topic_id}`)}>
                        Take Exam
                      </button>
                      <IconButton label="Archive topic" onClick={() => archive("topic_id", topic.topic_id, "Archive this topic?")}>
                        <FolderArchive size={18} />
                      </IconButton>
                    </div>
                  </TopicCard>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
    </div>
  );
}
