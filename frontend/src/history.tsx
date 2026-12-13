import { useEffect, useState } from "react";

export type Attempt = {
  id: number;
  unit_id: number;
  title: string;
  text: string;
  revision: number;
  score: number;
  created_at: string;
};

export function AttemptList({ attempts, timezone }: { attempts: Attempt[]; timezone?: string }) {
  return <ul className="attempt-list">
    {attempts.map((attempt) => <li key={attempt.id}>
      <h3>{attempt.title}</h3>
      {attempt.text !== attempt.title && <p>{attempt.text}</p>}
      <p>
        <strong>{attempt.score.toFixed(1)}/10</strong>
        {" · "}<time dateTime={attempt.created_at}>
          {new Date(attempt.created_at).toLocaleString(undefined, { timeZone: timezone })}
        </time>
        {attempt.revision > 1 && ` · Revision ${attempt.revision}`}
      </p>
      <a href={`/practice/units/${attempt.unit_id}`}>Practice this sentence again</a>
    </li>)}
  </ul>;
}

export function History() {
  const [attempts, setAttempts] = useState<Attempt[]>();
  const [error, setError] = useState("");
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      const response = await fetch("/api/practice/history", { signal: controller.signal });
      if (response.status === 401) throw new Error("Sign in to view your practice history.");
      if (!response.ok) throw new Error("Could not load your practice history.");
      const data: Attempt[] = await response.json();
      if (!controller.signal.aborted) setAttempts(data);
    }
    load().catch((error: Error) => {
      if (!controller.signal.aborted) setError(error.message);
    });
    return () => controller.abort();
  }, []);

  return (
    <section className="panel" aria-labelledby="history-title">
      <h1 id="history-title">Practice history</h1>
      {error && <p role="alert" className="error">{error}</p>}
      {!attempts && !error && <p role="status">Loading your practice history…</p>}
      {attempts?.length === 0 && <p>Your first scored attempt will show up here. <a href="/library">Find a text to practice</a>.</p>}
      {!!attempts?.length && <AttemptList attempts={attempts} />}
    </section>
  );
}
