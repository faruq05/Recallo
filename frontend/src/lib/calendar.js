/** Dates for the month view. Everything is in the visitor's own time zone. */

export const dayKey = (date) =>
  [date.getFullYear(), date.getMonth() + 1, date.getDate()].map((n) => String(n).padStart(2, "0")).join("-");

export const fromKey = (key) => {
  const [year, month, day] = key.split("-").map(Number);
  return new Date(year, month - 1, day);
};

/** Whole weeks, Sunday first, that cover the month. */
export function monthDays(year, month) {
  const lead = new Date(year, month, 1).getDay();
  const length = new Date(year, month + 1, 0).getDate();
  const cells = Math.ceil((lead + length) / 7) * 7;
  return Array.from({ length: cells }, (_, i) => new Date(year, month, 1 - lead + i));
}

/** The same time of day on another date. */
export function moveToDay(isoTime, key) {
  const time = new Date(isoTime);
  const next = fromKey(key);
  next.setHours(time.getHours(), time.getMinutes(), 0, 0);
  return next.toISOString();
}
