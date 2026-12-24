export const fullName = (user) => user?.user_metadata?.full_name || user?.user_metadata?.name || "";
export const displayName = (user) => fullName(user) || user?.email?.split("@")[0] || "You";
export const firstName = (user) => fullName(user).trim().split(/\s+/)[0];

export function initials(user) {
  const words = displayName(user).split(/[\s._-]+/).filter(Boolean);
  return ((words[0]?.[0] ?? "") + (words.length > 1 ? words.at(-1)[0] : "")).toUpperCase() || "R";
}
