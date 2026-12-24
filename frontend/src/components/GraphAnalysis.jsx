import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { formatScore } from "../lib/study";

const Tip = ({ active, payload }) => active && payload?.length ? (
  <div className="chart-tip">
    <span>Exam {payload[0].payload.attempt}</span>
    <strong>{payload[0].value}/10</strong>
  </div>
) : null;

/** The score of each exam on a topic, oldest first. */
export default function GraphAnalysis({ history }) {
  const data = history.map((a, i) => ({ attempt: i + 1, score: formatScore(a.score) }));
  return (
    <div role="img" aria-label={`Scores by exam: ${data.map((d) => d.score).join(", ")} out of 10`}>
      <ResponsiveContainer width="100%" height={220}>
        <LineChart data={data} margin={{ top: 12, right: 16, left: -18, bottom: 4 }}>
          <CartesianGrid stroke="var(--line-soft)" vertical={false} />
          <XAxis dataKey="attempt" tickFormatter={(n) => `Exam ${n}`} stroke="var(--muted)" tick={{ fontSize: 13 }} tickLine={false} axisLine={false} minTickGap={24} padding={{ left: 16, right: 16 }} />
          <YAxis domain={[0, 10]} ticks={[0, 5, 10]} stroke="var(--muted)" tick={{ fontSize: 13 }} tickLine={false} axisLine={false} />
          <Tooltip content={<Tip />} cursor={{ stroke: "var(--input-line)" }} />
          <Line type="monotone" dataKey="score" stroke="var(--gold)" strokeWidth={2}
            dot={{ r: 4, fill: "var(--gold)", stroke: "var(--surface-3)", strokeWidth: 2 }}
            activeDot={{ r: 6, fill: "var(--gold)", stroke: "var(--surface-3)", strokeWidth: 2 }} />
        </LineChart>
      </ResponsiveContainer>
    </div>
  );
}
