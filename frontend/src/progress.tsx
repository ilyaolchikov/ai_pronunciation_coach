import { useEffect, useState } from "react";
import { AttemptList, type Attempt } from "./history";

type Trend = { position: number; attempts: Attempt[] };
type ProgressData = {
  timezone: string;
  week: { days: { date: string; attempts: number }[]; practiced_days: number; goal_days: number | null };
  recent_attempts: Attempt[];
  trends: Trend[];
  recommendation: {
    slug: string;
    title: string;
    sound: string;
    flagged_attempts: number;
    distinct_sentences: number;
  } | null;
};

function Calendar({ week, timezone }: Pick<ProgressData, "week" | "timezone">) {
  const weekday = new Intl.DateTimeFormat(undefined, { weekday: "short", timeZone: "UTC" });
  return <section className="panel" aria-labelledby="weekly-title">
    <h2 id="weekly-title">This week</h2>
    <p>
      <strong>{week.practiced_days} {week.practiced_days === 1 ? "practice day" : "practice days"}</strong>
      {week.goal_days !== null && ` / ${week.goal_days} day goal`}
    </p>
    {week.goal_days !== null
      ? <progress aria-label="Weekly practice goal" value={Math.min(week.goal_days, week.practiced_days)} max={week.goal_days} />
      : <p><a href="/profile">Set a weekly goal</a></p>}
    <ul className="practice-week">
      {week.days.map((day) => <li key={day.date} data-practiced={day.attempts > 0}>
        <time dateTime={day.date}>{weekday.format(new Date(day.date))}</time>
        <span aria-label={`${day.attempts} scored attempts`}>{day.attempts}</span>
      </li>)}
    </ul>
    <p className="hint">Scored attempts by day · {timezone}</p>
  </section>;
}

function ScoreChart({ trends, timezone }: { trends: Trend[]; timezone: string }) {
  const [selected, setSelected] = useState(0);
  const trend = trends[selected];
  const formatter = new Intl.DateTimeFormat(undefined, {
    timeZone: timezone, month: "short", day: "numeric", hour: "numeric", minute: "2-digit",
  });
  return <section className="panel" aria-labelledby="trends-title">
    <h2 id="trends-title">Score over time</h2>
    {!trend ? <p>Practice the same sentence twice with the same scoring settings to see a comparison.</p> : <>
      {trends.length > 1 && <label>Score series
        <select value={selected} onChange={(event) => setSelected(Number(event.target.value))}>
          {trends.map(({ position, attempts }, index) => {
            const latest = attempts[attempts.length - 1];
            return <option key={latest.id} value={index}>
              {latest.title} · Sentence {position} · Revision {latest.revision} · {formatter.format(new Date(latest.created_at))}
            </option>;
          })}
        </select>
      </label>}
      <p><a href={`/practice/units/${trend.attempts[0].unit_id}`}>{trend.attempts[0].text}</a></p>
      <ol className="score-chart" aria-label="Practice scores, oldest to newest, on a scale from 0 to 10">
        {trend.attempts.map((attempt) => {
          const label = `${formatter.format(new Date(attempt.created_at))}: ${attempt.score.toFixed(1)} out of 10`;
          return <li key={attempt.id} title={label}>
            <span className="visually-hidden">{label}</span>
            <div className="score-bar" style={{ height: `${attempt.score * 10}%` }} aria-hidden="true" />
            <span className="score-label" aria-hidden="true">{attempt.score.toFixed(1)}</span>
          </li>;
        })}
      </ol>
      <p className="hint">Older to newer · Scores out of 10</p>
    </>}
  </section>;
}

export function Progress() {
  const [data, setData] = useState<ProgressData>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      const response = await fetch("/api/practice/progress", { signal: controller.signal });
      if (response.status === 401) throw new Error("Sign in to view your progress.");
      if (!response.ok) throw new Error("Could not load your progress.");
      setData(await response.json());
    }
    load().catch((error: Error) => {
      if (!controller.signal.aborted) setError(error.message);
    });
    return () => controller.abort();
  }, []);
  if (error) return <p role="alert" className="error">{error}</p>;
  if (!data) return <p role="status">Loading your progress…</p>;
  const drill = data.recommendation;
  return <>
    <h1>Your progress</h1>
    <section className="recommendation" aria-labelledby="drill-title">
      <h2 id="drill-title">What to practice next</h2>
      {drill ? <>
        <p>Try <strong>/{drill.sound}/</strong> in “{drill.title}.” The coach flagged this sound in
          { " " }{drill.flagged_attempts} recent attempts across {drill.distinct_sentences} sentences.</p>
        <a className="button" href={`/library/${drill.slug}`}>Open recommended drill</a>
      </> : <>
        <p>Practice a few different sentences to get a drill based on the sounds you’re working on.</p>
        <a className="button" href="/library">Find a sentence to practice</a>
      </>}
    </section>
    <Calendar week={data.week} timezone={data.timezone} />
    <ScoreChart trends={data.trends} timezone={data.timezone} />
    <section className="panel" aria-labelledby="recent-title">
      <h2 id="recent-title">Recent practice</h2>
      {data.recent_attempts.length
        ? <><AttemptList attempts={data.recent_attempts} timezone={data.timezone} /><p><a href="/history">View practice history</a></p></>
        : <p>Your first scored attempt will appear here.</p>}
    </section>
  </>;
}
