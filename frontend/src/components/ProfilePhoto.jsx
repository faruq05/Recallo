import { useRef, useState } from "react";
import { Camera, Trash2 } from "lucide-react";
import Avatar from "./Avatar";
import { avatarUrl, removeAvatar, uploadAvatar } from "../lib/avatar";
import { useFeedback } from "../context/FeedbackContext";

export default function ProfilePhoto({ user }) {
  const { notify } = useFeedback();
  const [busy, setBusy] = useState(false);
  const input = useRef(null);

  const run = async (work, done) => {
    setBusy(true);
    try {
      await work();
      notify(done);
    } catch (error) {
      notify(error.message, "danger");
    } finally {
      setBusy(false);
    }
  };

  return (
    <div className="profile-photo">
      <Avatar user={user} big />
      <input ref={input} type="file" accept="image/jpeg,image/png,image/webp" hidden aria-label="Choose a profile picture"
        onChange={(e) => {
          const file = e.target.files[0];
          e.target.value = "";
          if (file) run(() => uploadAvatar(user, file), "Picture updated.");
        }} />
      <div className="row-flex">
        <button type="button" className="text-link small" disabled={busy} onClick={() => input.current.click()}>
          <Camera size={15} /> {busy ? "Saving…" : avatarUrl(user) ? "Change photo" : "Add photo"}
        </button>
        {avatarUrl(user) && (
          <button type="button" className="text-link small" disabled={busy} onClick={() => run(() => removeAvatar(user), "Picture removed.")}>
            <Trash2 size={15} /> Remove
          </button>
        )}
      </div>
    </div>
  );
}
