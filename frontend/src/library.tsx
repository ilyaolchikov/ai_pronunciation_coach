import { useEffect, useState } from "react";
import { REFERENCE_PLAYBACK_RATE, soundLabel } from "./coaching";

type TextSummary = {
  slug: string;
  title: string;
  difficulty: string;
  target_sounds: string[];
  unit_count: number;
  first_unit_id: number | null;
};
type LibraryList = { texts: TextSummary[]; target_sounds: string[] };
type TextDetail = TextSummary & {
  units: { id: number; position: number; text: string; reference_audio_url: string | null }[];
};
type Resource<T> = { data?: T; error?: string };

function useLibraryResource<T>(path: string): Resource<T> {
  const [resource, setResource] = useState<Resource<T>>({});
  useEffect(() => {
    const controller = new AbortController();
    setResource({});
    async function load() {
      const response = await fetch(`/api/library/texts${path}`, { signal: controller.signal });
      if (response.status === 404) throw new Error("This reading text is unavailable.");
      if (!response.ok) throw new Error("The reading library could not be loaded. Try reloading.");
      const data: T = await response.json();
      if (!controller.signal.aborted) setResource({ data });
    }
    load().catch((error: Error) => {
      if (!controller.signal.aborted) setResource({ error: error.message });
    });
    return () => controller.abort();
  }, [path]);
  return resource;
}

function TextMetadata({ text }: { text: TextSummary }) {
  return (
    <>
      <p className="text-metadata">
        {text.difficulty} · {text.unit_count === 1 ? "1 sentence" : `${text.unit_count} sentences`}
      </p>
      {text.target_sounds.length > 0 && (
        <p className="sound-tags">{text.target_sounds.map((sound) => <span key={sound}>/{sound}/</span>)}</p>
      )}
    </>
  );
}

export function Library() {
  const params = new URLSearchParams(window.location.search);
  const [difficulty, setDifficulty] = useState(params.get("difficulty") ?? "");
  const [length, setLength] = useState(params.get("length") ?? "");
  const [targetSound, setTargetSound] = useState(params.get("target_sound") ?? "");
  const [sounds, setSounds] = useState<string[]>([]);
  const query = new URLSearchParams();
  if (difficulty) query.set("difficulty", difficulty);
  if (length) query.set("length", length);
  if (targetSound) query.set("target_sound", targetSound);
  const search = query.size ? `?${query}` : "";
  const { data, error } = useLibraryResource<LibraryList>(search);

  useEffect(() => {
    window.history.replaceState(null, "", `/library${search}`);
  }, [search]);
  useEffect(() => {
    if (data) setSounds(data.target_sounds);
  }, [data]);

  return (
    <>
      <section className="page-intro" aria-labelledby="library-title">
        <h1 id="library-title">Reading library</h1>
        <div className="actions library-filters">
          <label>Difficulty
            <select value={difficulty} onChange={(event) => setDifficulty(event.target.value)}>
              <option value="">Any difficulty</option>
              <option value="beginner">Beginner</option>
              <option value="intermediate">Intermediate</option>
              <option value="advanced">Advanced</option>
            </select>
          </label>
          <label>Length
            <select value={length} onChange={(event) => setLength(event.target.value)}>
              <option value="">Any length</option>
              <option value="sentence">Single sentence</option>
              <option value="passage">Passage</option>
            </select>
          </label>
          <label>Target sound
            <select value={targetSound} onChange={(event) => setTargetSound(event.target.value)}>
              <option value="">Any sound</option>
              {targetSound && !sounds.includes(targetSound) && (
                <option value={targetSound}>{soundLabel(targetSound)}</option>
              )}
              {sounds.map((sound) => <option key={sound} value={sound}>{soundLabel(sound)}</option>)}
            </select>
          </label>
        </div>
        {(difficulty || length || targetSound) && <button className="text-button" type="button"
          onClick={() => { setDifficulty(""); setLength(""); setTargetSound(""); }}>Clear filters</button>}
      </section>
      {error && <p role="alert" className="error">{error}</p>}
      {!data && !error && <p role="status">Loading reading texts…</p>}
      {data && <p role="status" className="hint">{data.texts.length
        ? `${data.texts.length} ${data.texts.length === 1 ? "text" : "texts"}`
        : "No reading texts match these filters."}</p>}
      {data && <ul className="library-list">
        {data.texts.map((text) => <li key={text.slug}>
          <div>
            <h2><a href={`/library/${text.slug}`}>{text.title}</a></h2>
            <TextMetadata text={text} />
          </div>
          {text.first_unit_id && <a className="button secondary" href={`/practice/units/${text.first_unit_id}`}
            aria-label={`${text.unit_count === 1 ? "Practice" : "Start passage"}: ${text.title}`}>
            {text.unit_count === 1 ? "Practice" : "Start passage"}
          </a>}
        </li>)}
      </ul>}
    </>
  );
}

export function LibraryText({ slug }: { slug: string }) {
  const { data, error } = useLibraryResource<TextDetail>(`/${slug}`);
  return (
    <>
      <p className="back-link"><a href="/library">← Library</a></p>
      {error && <p role="alert" className="error">{error}</p>}
      {!data && !error && <p role="status">Loading reading text…</p>}
      {data && <section className="panel" aria-labelledby="text-title">
        <h1 id="text-title">{data.title}</h1>
        <TextMetadata text={data} />
        {data.unit_count > 1 && data.first_unit_id && <p>
          <a className="button" href={`/practice/units/${data.first_unit_id}`}>Start passage</a>
        </p>}
        <ol className="reading-units" aria-label="Practice sentences">
          {data.units.map((unit) => (
            <li key={unit.id}>
              <p>{unit.text}</p>
              <a href={`/practice/units/${unit.id}`}>{data.unit_count === 1 ? "Practice" : `Practice sentence ${unit.position}`}</a>
              {unit.reference_audio_url && <audio
                controls preload="none" src={unit.reference_audio_url}
                aria-label={`Reference pronunciation for sentence ${unit.position}`}
                onLoadedMetadata={(event) => { event.currentTarget.playbackRate = REFERENCE_PLAYBACK_RATE; }}
              />}
            </li>
          ))}
        </ol>
      </section>}
    </>
  );
}
