/**
 * Reusable TypeScript/JavaScript client SDK for Kairo (Local Voice Intelligence Platform).
 * Works natively in Node 22+ and modern browsers (standard fetch + WebSocket).
 */

export interface VoiceProfile {
  id: string;
  name: string;
  engine: "kokoro" | "pocket_tts";
  languages: string[];
  gender: string;
  description: string;
  license: string;
  sample_rate: number;
}

export interface TranscriptionResponse {
  text: string;
  language?: string;
  duration_s?: number;
  inference_ms?: number;
  rtf?: number;
}

export interface SessionUpdateOptions {
  stt_profile?: string;
  language_mode?: "auto" | "en" | "hi" | "hinglish";
  voice?: string;
  speed?: number;
  denoiser_enabled?: boolean;
  smart_turn_enabled?: boolean;
  barge_in_enabled?: boolean;
  audio_output_encoding?: "binary_pcm16" | "base64_pcm16";
  initial_prompt?: string;
}

export interface RealtimeEvent {
  type: string;
  session_id?: string;
  seq?: number;
  ts_ms?: number;
  data: Record<string, unknown>;
}

export class KairoClient {
  readonly baseUrl: string;
  readonly wsUrl: string;

  constructor(baseUrl = "http://127.0.0.1:8765") {
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.wsUrl = this.baseUrl.replace(/^http/, "ws");
  }

  async health(): Promise<Record<string, unknown>> {
    const res = await fetch(`${this.baseUrl}/v1/health`);
    if (!res.ok) throw new Error(`Health check failed: ${res.status}`);
    return (await res.json()) as Record<string, unknown>;
  }

  async listVoices(): Promise<VoiceProfile[]> {
    const res = await fetch(`${this.baseUrl}/v1/voices`);
    if (!res.ok) throw new Error(`listVoices failed: ${res.status}`);
    const body = (await res.json()) as { voices: VoiceProfile[] };
    return body.voices;
  }

  async transcribeBlob(
    audio: Blob,
    filename = "audio.wav",
    model = "hinglish-balanced",
    language?: string
  ): Promise<TranscriptionResponse> {
    const form = new FormData();
    form.append("file", audio, filename);
    form.append("model", model);
    form.append("response_format", "verbose_json");
    if (language) form.append("language", language);

    const res = await fetch(`${this.baseUrl}/v1/audio/transcriptions`, {
      method: "POST",
      body: form,
    });
    if (!res.ok) throw new Error(`transcribe failed: ${res.status} ${await res.text()}`);
    return (await res.json()) as TranscriptionResponse;
  }

  async synthesizeSpeech(
    input: string,
    options: { voice?: string; format?: "wav" | "pcm" | "flac" | "ogg"; language?: string; speed?: number } = {}
  ): Promise<ArrayBuffer> {
    const res = await fetch(`${this.baseUrl}/v1/audio/speech`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        input,
        voice: options.voice ?? "en_british_emma",
        response_format: options.format ?? "wav",
        language: options.language ?? "auto",
        speed: options.speed ?? 1.0,
      }),
    });
    if (!res.ok) throw new Error(`synthesizeSpeech failed: ${res.status} ${await res.text()}`);
    return await res.arrayBuffer();
  }

  connectRealtime(handlers: {
    onEvent?: (ev: RealtimeEvent) => void;
    onAudioChunk?: (pcm16: ArrayBuffer) => void;
    onError?: (err: unknown) => void;
    onClose?: () => void;
  }): RealtimeSessionHandle {
    const ws = new WebSocket(`${this.wsUrl}/v1/realtime`);
    ws.binaryType = "arraybuffer";

    ws.onmessage = (msg) => {
      if (typeof msg.data === "string") {
        handlers.onEvent?.(JSON.parse(msg.data) as RealtimeEvent);
      } else if (msg.data instanceof ArrayBuffer) {
        handlers.onAudioChunk?.(msg.data);
      }
    };
    ws.onerror = (err) => handlers.onError?.(err);
    ws.onclose = () => handlers.onClose?.();

    const sendJson = (payload: Record<string, unknown>) => {
      if (ws.readyState === WebSocket.OPEN) {
        ws.send(JSON.stringify(payload));
      }
    };

    return {
      ready: new Promise<void>((resolve, reject) => {
        ws.onopen = () => resolve();
        ws.addEventListener("error", (e) => reject(e), { once: true });
      }),
      updateSession: (opts: SessionUpdateOptions) => sendJson({ type: "session.update", data: opts }),
      sendPcm16: (pcm16: ArrayBuffer | Uint8Array) => {
        if (ws.readyState === WebSocket.OPEN) ws.send(pcm16);
      },
      commitAudio: () => sendJson({ type: "audio.commit" }),
      speak: (text: string, final = true, replace = true) =>
        sendJson({ type: "tts.synthesize", data: { text, final, replace } }),
      sendToken: (delta: string, final = false) => sendJson({ type: "tts.token", data: { delta, final } }),
      pause: () => sendJson({ type: "tts.pause" }),
      resume: () => sendJson({ type: "tts.resume" }),
      togglePause: () => sendJson({ type: "tts.toggle_pause" }),
      interrupt: (reason = "client_cancel") => sendJson({ type: "tts.cancel", data: { reason } }),
      close: () => ws.close(),
    };
  }
}

export { KairoClient as VoicePlatformClient };

export interface RealtimeSessionHandle {
  ready: Promise<void>;
  updateSession(opts: SessionUpdateOptions): void;
  sendPcm16(pcm16: ArrayBuffer | Uint8Array): void;
  commitAudio(): void;
  speak(text: string, final?: boolean, replace?: boolean): void;
  sendToken(delta: string, final?: boolean): void;
  pause(): void;
  resume(): void;
  togglePause(): void;
  interrupt(reason?: string): void;
  close(): void;
}
