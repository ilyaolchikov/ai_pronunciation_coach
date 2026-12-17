import { useCallback, useEffect, useRef, useState, type ReactNode } from "react";
import { getPracticeUnit, score, type Feedback, type PracticeUnit, type WordPlayback } from "./api";
import { learnerTip, REFERENCE_PLAYBACK_RATE, repeatWord } from "./coaching";
import { createWordPlayer, microphoneMessage, record, recordingToWav } from "./recording";

type Scored = Extract<Feedback, { status: "scored" }>;
type ScoreBand = Scored["words"][number]["status"];
type Phase = "idle" | "permission" | "recording" | "preparing" | "scoring";

const wordStatusLabels: Record<ScoreBand, string> = {
  no_problem_detected: "Clear",
  warning: "Worth another try",
  review: "Needs practice",
};

function overallScoreBand(score: number): ScoreBand {
  if (score < 5) return "review";
  if (score < 8) return "warning";
  return "no_problem_detected";
}

function Prompt({ text, result, onPlayWord }: {
  text: string;
  result?: Scored;
  onPlayWord?: (playback: WordPlayback) => void;
}) {
  const plainPrompt = <h1 className="prompt">{text}</h1>;
  if (!result?.words.length) return plainPrompt;

  const highlights: ReactNode[] = [];
  const hasWordText = /[\p{L}\p{M}\p{N}]/u;
  let hasPlayableWords = false;
  let end = 0;
  for (const word of result.words) {
    // Use the scorer's tokens so abbreviations and numbers keep their original punctuation.
    const literal = word.text.replace(/[.*+?$^{}()|[\]\\]/g, "\\$&");
    const pattern = new RegExp(literal, "giu");
    pattern.lastIndex = end;
    const match = pattern.exec(text);
    if (!match?.[0]) return plainPrompt;
    const between = text.slice(end, match.index);
    if (hasWordText.test(between)) return plainPrompt;
    const { playback } = word;
    const label = wordStatusLabels[word.status];
    if (playback && onPlayWord) {
      hasPlayableWords = true;
      highlights.push(between, <button key={match.index} type="button" className="word-playback"
        data-score-band={word.status} aria-label={`Play your recording of ${match[0]} (${label})`}
        onClick={() => onPlayWord(playback)}>{match[0]}</button>);
    } else {
      highlights.push(between, <mark key={match.index} data-score-band={word.status}>
        {match[0]}<span className="visually-hidden"> ({label})</span>
      </mark>);
    }
    end = pattern.lastIndex;
  }
  const remainder = text.slice(end);
  if (hasWordText.test(remainder)) return plainPrompt;

  return <>
    <h1 className="prompt">{highlights}{remainder}</h1>
    {hasPlayableWords && <p className="hint">Select a word to hear it in your recording.</p>}
    <ul className="word-score-key" aria-label="Word highlight key">
      {Object.entries(wordStatusLabels)
        .filter(([status]) => result.words.some((word) => word.status === status))
        .map(([status, label]) => <li key={status}><mark data-score-band={status}>{label}</mark></li>)}
    </ul>
  </>;
}

function RecordingIndicator() {
  const [seconds, setSeconds] = useState(0);
  useEffect(() => {
    const startedAt = performance.now();
    const timer = window.setInterval(() => setSeconds(Math.floor((performance.now() - startedAt) / 1000)), 250);
    return () => window.clearInterval(timer);
  }, []);
  return <span className="recording-indicator" role="status">
    <span className="recording-dot" aria-hidden="true" />
    Recording <span className="recording-time" aria-hidden="true">0:{String(seconds).padStart(2, "0")}</span>
  </span>;
}

const metricLabels = [
  ["accuracy", "Pronunciation", "How closely you matched the expected sounds."],
  ["fluency", "Speaking flow", "How smoothly you read the sentence."],
  ["completeness", "Words read", "How much of the sentence the coach picked up."],
] as const;

function ScoreBreakdown({ metrics }: { metrics: Scored["metrics"] }) {
  if (Object.values(metrics).every((value) => value === null)) return null;
  return <details className="result-details">
    <summary>Score breakdown</summary>
    <dl className="metrics">
      {metricLabels.map(([key, label, description]) => {
        const value = metrics[key];
        return value === null ? null : <div className="metric" key={key}>
          <dt>{label}</dt>
          <dd className="metric-value">{Math.round(value * 100)}%</dd>
          <dd className="metric-bar"><meter max={1} value={value} aria-hidden="true" /></dd>
          <dd className="metric-description">{description}</dd>
        </div>;
      })}
    </dl>
  </details>;
}

const wordList = new Intl.ListFormat("en", { type: "conjunction" });

function Coaching({ feedback, children }: { feedback?: Feedback; children: ReactNode }) {
  const scored = feedback?.status === "scored" ? feedback : undefined;
  const summaryOnly = scored?.words.length === 0;
  const flagged = scored?.words.filter((word) => word.status !== "no_problem_detected") ?? [];
  const [tip, ...moreTips] = scored?.tips ?? [];
  const firstWord = tip ? undefined : (flagged.find((word) => word.status === "review") ?? flagged[0])?.text;
  const cue = tip ? learnerTip(tip) : firstWord && repeatWord(firstWord);
  const cuedWords = new Set(scored?.tips.flatMap((tip) =>
    Array.from(tip.matchAll(/“([^”]+)”/gu), ([, word]) => word.toLowerCase())));
  if (firstWord) cuedWords.add(firstWord.toLowerCase());
  const otherWords = [...new Set(flagged.map((word) => word.text))]
    .filter((word) => !cuedWords.has(word.toLowerCase()));
  const notes = [...new Set([...moreTips.map(learnerTip), ...(scored?.issues ?? [])])]
    .filter((note) => note !== cue);

  return <div className={feedback?.status === "retry" ? "feedback feedback-retry" : scored && "feedback"}
    data-score-band={scored && overallScoreBand(scored.score)}>
    <div aria-live="polite">
      {feedback?.status === "retry" && <>
        <h2>Let’s try that again</h2>
        <p>{feedback.issues[0] || feedback.message}</p>
      </>}
      {scored && <>
        <div className="feedback-heading">
          <h2>{summaryOnly ? "Practice saved" : cue ? "Practice result" : "Nice work"}</h2>
          <div className="result-score">
            <span className="result-score-label">Practice score</span>
            <div><strong>{scored.score.toFixed(1)}</strong> / 10</div>
            {scored.previous_score != null && <span className="hint">
              Previous {scored.previous_score.toFixed(1)} / 10
            </span>}
          </div>
        </div>
        {summaryOnly && <p>Your score was saved. You can still listen to the full recording.</p>}
        {cue ? <div className="feedback-cue">
          <h3>Try this next</h3>
          <p>{cue}</p>
        </div> : !summaryOnly && <p>The coach found no words to work on in this recording.</p>}
      </>}
    </div>
    <div className={feedback ? "recording-controls recording-controls-result" : "recording-controls"}>
      {children}
    </div>
    {scored && <>
      {(notes.length > 0 || otherWords.length > 0) && <details className="result-details">
        <summary>More to practice</summary>
        <ul className="practice-tips">
          {notes.map((note) => <li key={note}>{note}</li>)}
          {otherWords.length > 0 && <li>Also try {wordList.format(otherWords.map((word) => `“${word}”`))} slowly.</li>}
        </ul>
      </details>}
      <ScoreBreakdown metrics={scored.metrics} />
    </>}
  </div>;
}

export function Practice({ unitId, signedIn, canSignIn, csrfToken, queuedUnit, onBusyChange }: {
  unitId: number;
  signedIn?: boolean;
  canSignIn: boolean;
  csrfToken: string | undefined;
  queuedUnit?: Pick<PracticeUnit, "text" | "reference_audio_url">;
  onBusyChange?: (busy: boolean) => void;
}) {
  const [details, setDetails] = useState<PracticeUnit>();
  const unit = queuedUnit ?? details;
  const [audio, setAudio] = useState<Blob>();
  const [preview, setPreview] = useState<string>();
  const [feedback, setFeedback] = useState<Feedback>();
  const [phase, setPhase] = useState<Phase>("idle");
  const [error, setError] = useState("");
  const [listening, setListening] = useState(false);
  const activeRecording = useRef<Awaited<ReturnType<typeof record>> | null>(null);
  const submissionId = useRef<string | null>(null);
  const reference = useRef<HTMLAudioElement>(null);
  const spokenReference = useRef<SpeechSynthesisUtterance | null>(null);
  const recordingPreview = useRef<HTMLAudioElement>(null);
  const wordPlayer = useRef<ReturnType<typeof createWordPlayer> | null>(null);
  const lifetime = useRef<AbortSignal | null>(null);
  const busy = phase !== "idle";

  const stopReference = useCallback(() => {
    reference.current?.pause();
    if (spokenReference.current) {
      spokenReference.current = null;
      window.speechSynthesis.cancel();
    }
    setListening(false);
  }, []);

  const closeWordPlayer = useCallback(() => {
    wordPlayer.current?.close();
    wordPlayer.current = null;
  }, []);

  useEffect(() => {
    onBusyChange?.(busy);
  }, [busy, onBusyChange]);

  useEffect(() => {
    const controller = new AbortController();
    lifetime.current = controller.signal;
    if (!queuedUnit) {
      getPracticeUnit(unitId, controller.signal).then(setDetails).catch((error: Error) => {
        if (!controller.signal.aborted) setError(error.message);
      });
    }
    return () => {
      controller.abort();
      activeRecording.current?.cancel();
      stopReference();
      closeWordPlayer();
    };
  }, [unitId, queuedUnit, stopReference, closeWordPlayer]);

  useEffect(() => {
    if (!audio) {
      setPreview(undefined);
      return;
    }
    const url = URL.createObjectURL(audio);
    setPreview(url);
    return () => URL.revokeObjectURL(url);
  }, [audio]);

  function chooseAudio(next: Blob | undefined) {
    closeWordPlayer();
    submissionId.current = null;
    setAudio(next);
  }

  function stopPlayback() {
    stopReference();
    wordPlayer.current?.stop();
    recordingPreview.current?.pause();
  }

  async function playWord(playback: WordPlayback) {
    if (!audio || busy) return;
    stopReference();
    recordingPreview.current?.pause();
    setError("");
    try {
      const player = wordPlayer.current ??= createWordPlayer(audio);
      await player.play(playback);
    } catch {
      setError("Couldn’t play that word. You can still listen to the full recording.");
    }
  }

  function toggleReference() {
    if (!unit || busy) return;
    const player = reference.current;
    if (spokenReference.current || (player && !player.paused)) {
      stopReference();
      return;
    }

    setError("");
    wordPlayer.current?.stop();
    if (player) {
      recordingPreview.current?.pause();
      player.playbackRate = REFERENCE_PLAYBACK_RATE;
      void player.play().catch((error: unknown) => {
        if (!(error instanceof DOMException && error.name === "AbortError")) {
          setError("Couldn’t play the example.");
        }
      });
      return;
    }

    const synthesis = window.speechSynthesis;
    if (!synthesis || typeof window.SpeechSynthesisUtterance !== "function") {
      setError("This browser doesn’t support synthesized examples.");
      return;
    }

    const utterance = new SpeechSynthesisUtterance(unit.text);
    utterance.lang = "en-US";
    utterance.rate = REFERENCE_PLAYBACK_RATE;

    function finish(failed: boolean) {
      if (spokenReference.current !== utterance) return;
      spokenReference.current = null;
      setListening(false);
      if (failed) setError("Couldn’t play the synthesized example.");
    }

    utterance.onend = () => finish(false);
    utterance.onerror = () => finish(true);
    recordingPreview.current?.pause();
    spokenReference.current = utterance;
    setListening(true);
    try {
      synthesis.speak(utterance);
    } catch {
      finish(true);
    }
  }

  async function start() {
    const signal = lifetime.current;
    stopPlayback();
    setError("");
    setPhase("permission");
    try {
      const session = await record(
        (recording) => {
          activeRecording.current = null;
          setPhase("preparing");
          recordingToWav(recording)
            .then(chooseAudio)
            .catch((error: unknown) => setError(error instanceof DOMException
              ? "Couldn’t prepare that recording. Try recording again."
              : error instanceof Error ? error.message : "The recording could not be prepared."))
            .finally(() => setPhase("idle"));
        },
        (message) => {
          activeRecording.current = null;
          setError(message);
          setPhase("idle");
        },
      );
      if (signal?.aborted) {
        session.cancel();
        return;
      }
      activeRecording.current = session;
      chooseAudio(undefined);
      setFeedback(undefined);
      setPhase("recording");
    } catch (error) {
      if (signal?.aborted) return;
      setError(microphoneMessage(error));
      setPhase("idle");
    }
  }

  async function analyze() {
    if (!audio || !csrfToken) return;
    stopPlayback();
    setPhase("scoring");
    setError("");
    try {
      const submission = { unitId, id: submissionId.current ??= crypto.randomUUID() };
      const result = await score(audio, submission, csrfToken);
      setFeedback(result);
      if (result.status === "retry") chooseAudio(undefined);
    } catch (error) {
      setError(error instanceof Error ? error.message : "Analysis failed. Try again.");
    } finally {
      setPhase("idle");
    }
  }

  function primaryAction() {
    if (phase === "recording") {
      activeRecording.current?.stop();
      setPhase("preparing");
    } else if (phase === "idle") {
      if (audio && !feedback) void analyze();
      else void start();
    }
  }

  const locked = !signedIn || !csrfToken;
  const buttonText = {
    permission: "Waiting for microphone…", recording: "Stop recording", preparing: "Preparing…",
    scoring: "Checking…", idle: feedback ? "Record again" : audio ? "Check pronunciation" : "Start recording",
  }[phase];
  const exampleLabel = unit?.reference_audio_url
    ? (listening ? "Pause example" : "Listen to example")
    : (listening ? "Stop example" : "Listen to synthesized example");

  return <section className="practice" aria-label="Pronunciation practice">
    <div className="prompt-stage">
      {!queuedUnit && (details ? <div className="practice-context">
        {details.title === details.text ? <a href="/library">Library</a> : <a href={`/library/${details.slug}`}>{details.title}</a>}
        {details.unit_count > 1 && <span>Sentence {details.position} of {details.unit_count}</span>}
      </div> : <p className="hint">Read this aloud</p>)}
      <Prompt text={unit?.text ?? (error ? "Sentence unavailable" : "Loading sentence…")}
        result={feedback?.status === "scored" ? feedback : undefined}
        onPlayWord={audio && !busy ? (playback) => void playWord(playback) : undefined} />
      {unit?.reference_audio_url && (
        <audio ref={reference} preload="none" src={unit.reference_audio_url}
          onPlay={() => setListening(true)} onPause={() => setListening(false)} onEnded={() => setListening(false)} />
      )}
      {unit && <button className="secondary" type="button" disabled={busy} onClick={toggleReference}>
        {exampleLabel}
      </button>}
    </div>
    <Coaching feedback={feedback}>
      {phase === "recording" && <RecordingIndicator />}
      {busy && phase !== "recording" && <span role="status" className="visually-hidden">{buttonText}</span>}
      <div className="actions practice-actions">
        {locked ? (signedIn === false && canSignIn
          ? <button type="submit" form="learner-sign-in">Sign in to practice</button>
          : <p className="hint">{signedIn === undefined ? "Checking sign-in…" : "Sign-in is unavailable."}</p>) : <>
          <button type="button" className={phase === "recording" ? "stop-recording" : undefined}
            disabled={!unit || (busy && phase !== "recording")} onClick={primaryAction}>
            {buttonText}
          </button>
          {!busy && audio && !feedback && <button className="secondary" type="button"
            onClick={() => void start()}>Record again</button>}
          {feedback?.status === "scored" && details?.next_unit_id && (
            <a className="button secondary" href={`/practice/units/${details.next_unit_id}`}>Next sentence</a>
          )}
        </>}
      </div>
      {preview && phase !== "recording" && <div className="recording-preview">
        <p className="hint">Your recording</p>
        <audio ref={recordingPreview} aria-label="Your recording" controls src={preview} onPlay={() => {
          stopReference();
          wordPlayer.current?.stop();
        }} />
      </div>}
      {!locked && !audio && phase === "idle" && !feedback && (
        <p className="hint">Read the sentence aloud. You have up to 15 seconds.</p>
      )}
      {feedback?.status === "scored" && details && details.unit_count > 1 &&
        !details.next_unit_id && <p><a href={`/library/${details.slug}`}>Finish passage</a></p>}
      {error && <p className="error" role="alert">{error}</p>}
    </Coaching>
  </section>;
}
