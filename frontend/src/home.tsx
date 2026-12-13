import { useEffect, useState } from "react";
import { learnerTip, soundLabel } from "./coaching";
import { Practice } from "./practice";

type Choice = {
  unit_id: number;
  text: string;
  reference_audio_url: string | null;
  kind: "targeted" | "retry" | "new" | "review";
  tip: string | null;
};

type HomeData = { target_sound: string | null; choices: Choice[] };

export function PracticeHome({ signedIn, canSignIn, csrfToken }: {
  signedIn?: boolean;
  canSignIn: boolean;
  csrfToken: string | undefined;
}) {
  const [data, setData] = useState<HomeData>();
  const [error, setError] = useState("");
  const [selectedId, setSelectedId] = useState(() => Number(new URLSearchParams(window.location.search).get("sentence")));
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      const response = await fetch("/api/practice/home", { signal: controller.signal });
      if (!response.ok) throw new Error("Couldn’t load your practice sentences. Try refreshing the page.");
      setData(await response.json());
    }
    load().catch((error: Error) => {
      if (!controller.signal.aborted) setError(error.message);
    });
    return () => controller.abort();
  }, []);

  const choices = data?.choices ?? [];
  const index = Math.max(choices.findIndex((choice) => choice.unit_id === selectedId), 0);
  const current = choices[index];

  function next() {
    const unitId = choices[(index + 1) % choices.length].unit_id;
    setSelectedId(unitId);
    const url = new URL(window.location.href);
    url.searchParams.set("sentence", String(unitId));
    window.history.replaceState(window.history.state, "", url);
  }

  return <div className="practice-home">
    {error && <p role="alert" className="error">{error}</p>}
    {!data && !error && <p role="status">Finding sentences…</p>}
    {data?.choices.length === 0 && <p>The reading library doesn’t have any published sentences yet.</p>}
    {current && <>
      <p className="hint" aria-hidden="true">Sentence {index + 1} of {choices.length}</p>
      <p className="visually-hidden" aria-live="polite">
        Sentence {index + 1} of {choices.length}. {current.text}
      </p>
      {current.kind === "targeted" && data?.target_sound && (
        <p className="hint">Focus on {soundLabel(data.target_sound)}</p>
      )}
      {current.tip && <p className="hint">From your last attempt. {learnerTip(current.tip)}</p>}
      <Practice key={current.unit_id} unitId={current.unit_id} queuedUnit={current}
        signedIn={signedIn} canSignIn={canSignIn} csrfToken={csrfToken} onBusyChange={setBusy} />
    </>}
    <div className="actions home-navigation">
      {choices.length > 1 && <button className="secondary" type="button" disabled={busy} onClick={next}>Next</button>}
      <a href="/library">Browse library</a>
    </div>
  </div>;
}
