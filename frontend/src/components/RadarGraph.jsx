import { PolarAngleAxis, PolarGrid, PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer, Tooltip } from "recharts";
import { TrendingDown, TrendingUp } from "lucide-react";

const short = (title) => (title.length > 18 ? `${title.slice(0, 17)}…` : title);
const Tip = ({ active, payload }) => active && payload?.length ? (
  <div className="chart-tip"><span>{payload[0].payload.title}</span><strong>{payload[0].value}/10</strong></div>
) : null;

/** Strong and weak topics of one file: their share, the latest scores as a radar, and the full lists. */
export default function RadarGraph({ dataObj: { strong, weak } }) {
  const all = [...strong, ...weak];
  const strongShare = Math.round((strong.length / all.length) * 100);
  const sides = [
    { name: "Strong topics", list: strong, share: strongShare, tone: "good", Icon: TrendingUp },
    { name: "Weak topics", list: weak, share: 100 - strongShare, tone: "bad", Icon: TrendingDown },
  ];
  return (
    <div className="stack">
      <div className="share-bar" role="img" aria-label={`${strongShare}% strong, ${100 - strongShare}% weak`}>
        {sides.filter((s) => s.list.length).map((s) => <span key={s.name} className={s.tone} style={{ flexGrow: s.list.length }} />)}
      </div>
      {all.length >= 3 && (
        <ResponsiveContainer width="100%" height={300}>
          <RadarChart data={all} outerRadius="70%">
            <PolarGrid stroke="var(--line)" />
            <PolarAngleAxis dataKey="title" tickFormatter={short} tick={{ fill: "var(--ink)", fontSize: 13 }} />
            <PolarRadiusAxis domain={[0, 10]} tick={false} axisLine={false} />
            <Radar dataKey="latestScore" stroke="var(--gold)" strokeWidth={2} fill="var(--gold)" fillOpacity={0.25} dot={{ r: 4, fill: "var(--gold)", fillOpacity: 1 }} />
            <Tooltip content={<Tip />} />
          </RadarChart>
        </ResponsiveContainer>
      )}
      <div className="pair">
        {sides.map(({ name, list, share, tone, Icon }) => (
          <div key={name}>
            <h3 className="row-flex panel-title"><Icon size={18} className={tone} />{name} ({list.length}, {share}%)</h3>
            <ul className="rows">
              {list.length === 0 && <li className="muted">None</li>}
              {list.map((t) => <li key={t.topic_id}><span className="break">{t.title}</span><strong className="push num">{t.latestScore}/10</strong></li>)}
            </ul>
          </div>
        ))}
      </div>
    </div>
  );
}
