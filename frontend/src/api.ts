type WordStatus = "no_problem_detected" | "warning" | "review";

export type WordPlayback = { start_ms: number; end_ms: number };

export type Feedback =
  | {
      status: "scored";
      score: number;
      metrics: { accuracy: number | null; fluency: number | null; completeness: number | null };
      words: { text: string; status: WordStatus; playback?: WordPlayback | null }[];
      tips: string[];
      issues: string[];
      previous_score?: number | null;
    }
  | { status: "retry"; message: string; issues: string[] };

export type PracticeUnit = {
  text: string;
  title: string;
  slug: string;
  position: number;
  unit_count: number;
  next_unit_id: number | null;
  reference_audio_url: string | null;
};

export async function getPracticeUnit(id: number, signal: AbortSignal): Promise<PracticeUnit> {
  const response = await fetch(`/api/practice/units/${id}`, { signal });
  if (response.status === 404) throw new Error("This practice sentence is unavailable.");
  if (!response.ok) throw new Error("Could not load this practice sentence.");
  return response.json();
}

type SavedSubmission = { unitId: number; id: string };

export async function score(audio: Blob, submission: SavedSubmission, csrfToken: string): Promise<Feedback> {
  const response = await fetch(`/api/practice/units/${submission.unitId}/attempts`, {
    method: "POST",
    headers: {
      "Content-Type": "application/octet-stream",
      "X-CSRFToken": csrfToken,
      "X-Submission-ID": submission.id,
    },
    body: audio,
  });
  if (response.status === 401) throw new Error("Sign in to score this recording and save your practice.");
  if (response.status === 403) throw new Error("Your session changed. Sign in or refresh the page, then try again.");
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) {
    throw new Error(data?.message ?? "Analysis is unavailable. Check the local API and try again.");
  }
  return data as Feedback;
}
