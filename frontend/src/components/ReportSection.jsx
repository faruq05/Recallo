import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { X } from "lucide-react";
import TextareaAutosize from "react-textarea-autosize";
import IconButton from "./IconButton";

const CITATION = /\[P(\d+)(?: p\.(\d+))?\]/g;
/* Turns [P1 p.4] into a link the renderer can catch. */
const linked = (text) => text.replace(CITATION, (match, n, page) => `[${match.slice(1, -1)}](#cite-${n}-${page || 0})`);

function Cite({ n, page, onCite, children }) {
  return <button type="button" className="cite" onClick={() => onCite(Number(n), Number(page) || null)}>{children}</button>;
}

function Text({ children, onCite }) {
  const components = {
    a: ({ node: _node, href, children: label, ...props }) => {
      const found = href?.match(/^#cite-(\d+)-(\d+)$/);
      return found ? <Cite n={found[1]} page={found[2]} onCite={onCite}>{label}</Cite>
        : <a {...props} href={href} target="_blank" rel="noopener noreferrer">{label}</a>;
    },
  };
  return <ReactMarkdown remarkPlugins={[remarkGfm]} components={components}>{linked(children)}</ReactMarkdown>;
}

/* A table cell: plain lines with clickable citations. */
function CellText({ text, onCite }) {
  return text.split("\n").map((line, i) => {
    const parts = line.split(/(\[P\d+(?: p\.\d+)?\])/);
    return (
      <p key={i}>
        {parts.map((part, j) => {
          const found = part.match(/^\[P(\d+)(?: p\.(\d+))?\]$/);
          return found ? <Cite key={j} n={found[1]} page={found[2]} onCite={onCite}>{part.slice(1, -1)}</Cite> : part;
        })}
      </p>
    );
  });
}

function Table({ table, editing, onChange, onCite }) {
  const cell = (r, c, value) => onChange({
    ...table, rows: table.rows.map((row, i) => (i === r ? row.map((v, j) => (j === c ? value : v)) : row)),
  });
  const removeColumn = (c) => onChange({
    columns: table.columns.filter((_, j) => j !== c), rows: table.rows.map((row) => row.filter((_, j) => j !== c)),
  });
  return (
    <div className="matrix-scroll" tabIndex={0} role="region" aria-label="Table">
      <table className="matrix">
        <thead>
          <tr>
            {table.columns.map((column, c) => (
              <th key={c} scope="col">
                <span>{column}</span>
                {editing && c > 0 && <IconButton label={`Remove column ${column}`} onClick={() => removeColumn(c)}><X size={14} /></IconButton>}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {table.rows.map((row, r) => (
            <tr key={r}>
              {row.map((value, c) => (
                <td key={c}>
                  {editing ? (
                    <TextareaAutosize className="form-control form-control-sm" value={value} minRows={2}
                      aria-label={`${table.columns[c]}, row ${r + 1}`} onChange={(e) => cell(r, c, e.target.value)} />
                  ) : <CellText text={value} onCite={onCite} />}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** One section of a report, for reading or editing. `children` are its actions. */
export default function ReportSection({ item, editing, onChange, onCite, children }) {
  const Heading = item.level === 2 ? "h2" : "h3";
  return (
    <section id={`s-${item.id}`} className="report-section">
      {item.badge && <span className={`chip ${item.badge.startsWith("Evidence") ? "good" : "gold"}`}>{item.badge}</span>}
      {editing ? (
        <input className="form-control" aria-label="Section heading" maxLength={200} value={item.title}
          onChange={(e) => onChange({ ...item, title: e.target.value })} />
      ) : <Heading className="break">{item.title}</Heading>}
      {item.meta && <p className="small muted">{item.meta.map(([k, v]) => `${k}: ${v}`).join(" · ")}</p>}
      {editing && (item.markdown || !item.table) ? (
        <TextareaAutosize className="form-control" minRows={3} aria-label={`${item.title} text`} value={item.markdown}
          onChange={(e) => onChange({ ...item, markdown: e.target.value })} />
      ) : item.markdown ? <div className="prose"><Text onCite={onCite}>{item.markdown}</Text></div> : null}
      {item.table && <Table table={item.table} editing={editing} onCite={onCite} onChange={(table) => onChange({ ...item, table })} />}
      {children}
    </section>
  );
}
