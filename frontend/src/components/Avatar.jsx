import { useState } from "react";
import { avatarUrl } from "../lib/avatar";
import { initials } from "../lib/person";

/** The person's picture, or their initials when there is none or it does not load. */
export default function Avatar({ user, big = false }) {
  const url = avatarUrl(user);
  const [failed, setFailed] = useState("");
  return (
    <span className={`avatar ${big ? "big" : ""}`} aria-hidden="true">
      {url && failed !== url
        ? <img src={url} alt="" referrerPolicy="no-referrer" onError={() => setFailed(url)} />
        : initials(user)}
    </span>
  );
}
