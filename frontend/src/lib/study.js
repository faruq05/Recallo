/** Small calculations shared by the study pages. */

export const formatScore = (score) => +score.toFixed(1);
export const toneOf = (score) => (score >= 8 ? "good" : score >= 6 ? "gold" : "bad");
export const formatDay = (value) => new Date(value).toLocaleDateString([], { day: "numeric", month: "short", year: "numeric" });
export const formatTime = (value) => new Date(value).toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
export const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

/** The database sends review dates without a time. Read them as local days, not as midnight UTC. */
export const localDay = (date) => new Date(`${date}T00:00:00`);

const dayKey = (value) => new Date(value).toDateString();
const daysAgo = (count) => {
  const day = new Date();
  day.setDate(day.getDate() - count);
  return day;
};

/** Days in a row with at least one exam. Today not being done yet does not break it. */
export function examStreak(attempts) {
  const days = new Set(attempts.map((a) => dayKey(a.submitted_at)));
  let streak = 0;
  for (let i = days.has(dayKey(new Date())) ? 0 : 1; days.has(dayKey(daysAgo(i))); i++) streak++;
  return streak;
}

/** Exams on each of the last seven days, oldest first. */
export function lastWeek(attempts) {
  return Array.from({ length: 7 }, (_, i) => {
    const day = daysAgo(6 - i);
    return {
      day: day.toLocaleDateString([], { weekday: "short" }),
      exams: attempts.filter((a) => dayKey(a.submitted_at) === day.toDateString()).length,
      today: i === 6,
    };
  });
}

/** "Today", "Tomorrow", "3 days overdue" or the date. */
export function reviewLabel(date) {
  const today = new Date();
  today.setHours(0, 0, 0, 0);
  const days = Math.round((localDay(date) - today) / 86_400_000);
  if (days < 0) return { text: `${plural(-days, "day")} overdue`, due: true };
  if (days === 0) return { text: "Today", due: true };
  if (days === 1) return { text: "Tomorrow", due: false };
  return { text: formatDay(localDay(date)), due: false };
}
