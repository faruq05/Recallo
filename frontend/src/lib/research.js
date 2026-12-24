import {
  Atom, BookOpen, Brain, Cpu, FileSearch, FlaskConical, GitCompareArrows, Globe, GraduationCap, HeartPulse,
  Lightbulb, Microscope, Route, ScanSearch, Shield, Table2,
} from "lucide-react";
import { api, API_URL } from "./api";
import { supabase } from "./supabase";

export const ICONS = {
  flask: FlaskConical, microscope: Microscope, brain: Brain, shield: Shield, heart: HeartPulse,
  cpu: Cpu, book: BookOpen, globe: Globe, atom: Atom, graduation: GraduationCap,
};

export const MAX_PAPER_BYTES = 10 * 1024 * 1024;
export const MAX_SELECTED = 8;

export const FEATURES = [
  { kind: "analysis", icon: FileSearch, name: "Research Paper Analyzer", short: "Paper Analysis", min: 1,
    text: "Problem, method, data, results, limitations and future work of each paper, with page references." },
  { kind: "matrix", icon: Table2, name: "Literature Review Matrix", short: "Literature Matrix", min: 1,
    text: "An editable comparison table of your papers. Export it to CSV or Excel." },
  { kind: "gaps", icon: ScanSearch, name: "AI Research Gap Finder", short: "Research Gaps", min: 1,
    text: "Gaps backed by evidence from your papers, kept apart from speculative ideas." },
  { kind: "topics", icon: Lightbulb, name: "AI Research Topic Generator", short: "Research Topics", min: 1,
    text: "Topic proposals that fit your time, level and resources. Save the ones you like." },
  { kind: "comparison", icon: GitCompareArrows, name: "Research Paper Comparison", short: "Paper Comparison", min: 2,
    text: "Similarities, differences and conflicting findings between two or more papers." },
  { kind: "methodology", icon: Route, name: "Research Methodology Builder", short: "Methodology", min: 1,
    text: "A full methodology you can edit, rewrite section by section and view as a workflow." },
];

export const featureOf = (kind) => FEATURES.find((f) => f.kind === kind);

export const OPTION_FIELDS = {
  topics: [
    { key: "area", label: "Preferred research area" },
    { key: "difficulty", label: "Difficulty level", choices: ["Beginner", "Intermediate", "Advanced"] },
    { key: "time", label: "Available time", placeholder: "For example, 6 months" },
    { key: "resources", label: "Available resources", placeholder: "For example, one laptop and free cloud GPUs" },
    { key: "method", label: "Preferred methodology" },
    { key: "constraints", label: "Research constraints" },
  ],
  methodology: [
    { key: "topic", label: "Research topic to plan", placeholder: "Leave empty to use the container objective" },
    { key: "focus", label: "Anything to focus on" },
  ],
};
export const FOCUS_ONLY = [{ key: "focus", label: "Anything to focus on" }];

export const day = (value) => new Date(value).toLocaleDateString(undefined, { day: "numeric", month: "short", year: "numeric" });
export const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** Upload one PDF, reporting progress. `fetch` cannot, so this uses XMLHttpRequest. */
export async function uploadPaper(containerId, file, onProgress) {
  const { data } = await supabase.auth.getSession();
  const form = new FormData();
  form.append("file", file);
  return new Promise((resolve, reject) => {
    const request = new XMLHttpRequest();
    request.open("POST", `${API_URL}/api/research/containers/${containerId}/papers`);
    if (data.session) request.setRequestHeader("Authorization", `Bearer ${data.session.access_token}`);
    request.upload.onprogress = (e) => { if (e.lengthComputable) onProgress(Math.round((e.loaded / e.total) * 100)); };
    request.onload = () => {
      let body = null;
      try { body = JSON.parse(request.responseText); } catch { /* not JSON */ }
      if (request.status >= 200 && request.status < 300) resolve(body);
      else reject(new Error(body?.error || "The upload failed. Please try again."));
    };
    request.onerror = () => reject(new Error("Could not reach Recallo. Check your connection and try again."));
    request.send(form);
  });
}

export async function download(path, filename) {
  const { data } = await supabase.auth.getSession();
  const response = await fetch(`${API_URL}/api${path}`, {
    headers: data.session ? { Authorization: `Bearer ${data.session.access_token}` } : {},
  });
  if (!response.ok) throw new Error((await response.json().catch(() => null))?.error || "The download failed.");
  const url = URL.createObjectURL(await response.blob());
  const link = Object.assign(document.createElement("a"), { href: url, download: filename });
  link.click();
  URL.revokeObjectURL(url);
}

/** Open a stored paper in a new tab, at a page if one is given. */
export async function openPaper(paperId, page) {
  // Opened before the request, or the browser would block it as a pop-up.
  const tab = window.open("", "_blank");
  if (!tab) throw new Error("Allow pop-ups for Recallo to open papers.");
  try {
    const { url } = await api(`/research/papers/${paperId}/link`);
    tab.opener = null;
    tab.location.replace(page ? `${url}#page=${page}` : url);
  } catch (error) {
    tab.close();
    throw error;
  }
}

const running = new Map();

/** Ask for a report's next step. A step already in flight is shared, never sent twice. */
export function runStep(reportId) {
  if (!running.has(reportId)) {
    running.set(reportId, api(`/research/reports/${reportId}/step`, { method: "POST" })
      .finally(() => running.delete(reportId)));
  }
  return running.get(reportId);
}

/** The whole report as Markdown, for the clipboard. */
export function asMarkdown(report) {
  const lines = [`# ${report.title}`, ""];
  for (const item of report.content.sections || []) {
    lines.push(`${"#".repeat(item.level)} ${item.title}`, "");
    if (item.badge) lines.push(`*${item.badge}*`, "");
    if (item.meta) lines.push(item.meta.map(([k, v]) => `${k}: ${v}`).join(" · "), "");
    if (item.markdown) lines.push(item.markdown, "");
    if (item.table) {
      const row = (cells) => `| ${cells.map((c) => c.replace(/\|/g, "\\|").replace(/\n/g, " ")).join(" | ")} |`;
      lines.push(row(item.table.columns), row(item.table.columns.map(() => "---")), ...item.table.rows.map(row), "");
    }
  }
  if (report.content.workflow?.length) lines.push("## Workflow", "", report.content.workflow.join(" → "), "");
  lines.push("## Sources", "");
  for (const s of report.sources) lines.push(`- [P${s.n}] ${s.title} (${s.filename})`);
  return lines.join("\n");
}
