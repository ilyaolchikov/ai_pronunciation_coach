import type { WordPlayback } from "./api";

const MIME_TYPES = ["audio/webm;codecs=opus", "audio/mp4"];
const MAX_AUDIO_BYTES = 10 * 1024 * 1024;
const MAX_SECONDS = 15;
const SAMPLE_RATE = 16000;

export function microphoneMessage(error: unknown): string {
  if (error instanceof DOMException) {
    if (error.name === "NotAllowedError") {
      return "Microphone access was denied. Allow it in your browser’s site settings and try again.";
    }
    if (error.name === "NotFoundError") {
      return "No microphone was found. Connect one and try again.";
    }
  }
  return "The microphone could not be started. Check your device and try again.";
}

export async function record(
  onRecording: (audio: Blob) => void,
  onError: (message: string) => void,
): Promise<{ stop: () => void; cancel: () => void }> {
  if (!navigator.mediaDevices?.getUserMedia || !globalThis.MediaRecorder) {
    throw new Error("Microphone recording is unavailable");
  }
  const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
  const release = () => stream.getTracks().forEach((track) => track.stop());
  try {
    const mimeType = MIME_TYPES.find((type) => MediaRecorder.isTypeSupported(type));
    const recorder = new MediaRecorder(stream, mimeType ? { mimeType } : undefined);
    const chunks: Blob[] = [];
    let cancelled = false;
    const stop = () => {
      if (recorder.state === "recording") recorder.stop();
    };
    const timer = window.setTimeout(stop, (MAX_SECONDS - 0.25) * 1000);
    const cleanup = () => {
      window.clearTimeout(timer);
      release();
    };
    recorder.ondataavailable = (event) => {
      if (event.data.size) chunks.push(event.data);
    };
    recorder.onerror = () => {
      if (cancelled) return;
      cancelled = true;
      cleanup();
      onError("Recording failed. Try recording again.");
    };
    recorder.onstop = () => {
      cleanup();
      if (!cancelled) onRecording(new Blob(chunks, { type: recorder.mimeType }));
    };
    try {
      recorder.start();
    } catch (error) {
      cleanup();
      throw error;
    }
    return {
      stop,
      cancel: () => {
        cancelled = true;
        stop();
        cleanup();
      },
    };
  } catch (error) {
    release();
    throw error;
  }
}

export async function recordingToWav(recording: Blob): Promise<Blob> {
  if (!recording.size || recording.size > MAX_AUDIO_BYTES) {
    throw new Error("The recording is empty or too large. Try recording again.");
  }
  const context = new OfflineAudioContext(1, 1, SAMPLE_RATE);
  const audio = await context.decodeAudioData(await recording.arrayBuffer());
  if (audio.duration > MAX_SECONDS) {
    throw new Error("Keep the recording to 15 seconds or less.");
  }

  const channels = Array.from({ length: audio.numberOfChannels }, (_, i) =>
    audio.getChannelData(i),
  );
  const bytes = new ArrayBuffer(44 + 2 * audio.length);
  const wav = new DataView(bytes);
  const tag = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) wav.setUint8(offset + i, value.charCodeAt(i));
  };
  tag(0, "RIFF");
  wav.setUint32(4, bytes.byteLength - 8, true);
  tag(8, "WAVE");
  tag(12, "fmt ");
  wav.setUint32(16, 16, true);
  wav.setUint16(20, 1, true); // PCM
  wav.setUint16(22, 1, true); // mono
  wav.setUint32(24, audio.sampleRate, true);
  wav.setUint32(28, audio.sampleRate * 2, true);
  wav.setUint16(32, 2, true);
  wav.setUint16(34, 16, true);
  tag(36, "data");
  wav.setUint32(40, bytes.byteLength - 44, true);
  for (let i = 0; i < audio.length; i++) {
    const mean = channels.reduce((sum, channel) => sum + channel[i], 0) / channels.length;
    const sample = Math.max(-1, Math.min(1, mean));
    wav.setInt16(44 + 2 * i, Math.round(sample * (sample < 0 ? 32768 : 32767)), true);
  }
  return new Blob([bytes], { type: "audio/wav" });
}

export function createWordPlayer(recording: Blob) {
  const context = new AudioContext();
  const decoded = recording.arrayBuffer().then((bytes) => context.decodeAudioData(bytes));
  let source: AudioBufferSourceNode | undefined;
  let generation = 0;

  function stop() {
    generation += 1;
    source?.stop();
    source = undefined;
  }

  return {
    async play({ start_ms, end_ms }: WordPlayback) {
      stop();
      const request = generation;
      try {
        const [, buffer] = await Promise.all([context.resume(), decoded]);
        if (request !== generation) return;
        const offset = start_ms / 1000;
        const duration = Math.min(buffer.duration, end_ms / 1000) - offset;
        if (offset < 0 || !(duration > 0)) throw new Error("Invalid word playback range");

        const next = context.createBufferSource();
        next.buffer = buffer;
        next.connect(context.destination);
        next.onended = () => {
          next.disconnect();
          if (source === next) source = undefined;
        };
        next.start(0, offset, duration);
        source = next;
      } catch (error) {
        if (request === generation) throw error;
      }
    },
    stop,
    close() {
      stop();
      void context.close();
    },
  };
}
