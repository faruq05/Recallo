const compact = new Intl.NumberFormat("en", { notation: "compact", maximumFractionDigits: 1 });
const plain = new Intl.NumberFormat("en");
export const count = (n) => (Math.abs(n) >= 100_000 ? compact : plain).format(n ?? 0);
export const short = (n) => compact.format(n ?? 0);
/** Costs are often fractions of a cent, so small ones get more digits. */
export const usd = (n) => `$${(n ?? 0).toLocaleString("en", { minimumFractionDigits: 2, maximumFractionDigits: n > 0 && n < 1 ? 4 : 2 })}`;
export const ms = (n) => n == null ? "–" : n >= 1000 ? `${(n / 1000).toFixed(1)} s` : `${n} ms`;
export const day = (iso) => new Date(`${iso.slice(0, 10)}T00:00:00`).toLocaleDateString("en", { month: "short", day: "numeric" });
export const date = (iso) => iso ? new Date(iso).toLocaleDateString("en", { year: "numeric", month: "short", day: "numeric" }) : "–";
export const moment = (iso) => new Date(iso).toLocaleString("en", { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });

export function ago(iso) {
  if (!iso) return "Never";
  const minutes = Math.round((Date.now() - new Date(iso)) / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes} min ago`;
  if (minutes < 60 * 24) return `${Math.round(minutes / 60)} h ago`;
  return minutes < 60 * 24 * 7 ? `${Math.round(minutes / 1440)} d ago` : date(iso);
}

/** An empty number field means "no limit" or "the default". Anything unreadable is left for the server to refuse. */
export const toNumber = (text) => String(text ?? "").trim() === "" ? null : Number.isNaN(Number(text)) ? text : Number(text);
export const ROLES = { master: "Master Admin", admin: "Admin", viewer: "Viewer" };

const LETTERS = "abcdefghjkmnpqrstuvwxyzABCDEFGHJKMNPQRSTUVWXYZ23456789";
/** 14 characters without look-alikes, for a first password. */
export function randomPassword() {
  let out = "";
  while (out.length < 14) {
    const [byte] = crypto.getRandomValues(new Uint8Array(1));
    if (byte < 256 - (256 % LETTERS.length)) out += LETTERS[byte % LETTERS.length];
  }
  return out;
}
