"use client";

import Image from "next/image";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";

interface SlideSnapshot {
  url: string;
  timestamp: number;
  width: number;
  height: number;
}

const modelId = "Xenova/whisper-tiny.en";

declare global {
  interface Window {
    __asrPipelinePromise?: Promise<any>;
  }
}

async function getPipeline() {
  if (typeof window === "undefined") {
    throw new Error("ASR pipeline can only be created in the browser");
  }

  if (!window.__asrPipelinePromise) {
    const transformers = await import("@xenova/transformers");
    const { pipeline, env } = transformers;
    const envAny = env as any;
    envAny.allowLocalModels = false;
    envAny.backends = envAny.backends ?? {};
    envAny.backends.onnx = envAny.backends.onnx ?? {};
    envAny.backends.onnx.wasm = envAny.backends.onnx.wasm ?? {};
    envAny.backends.onnx.wasm.numThreads = 1;
    window.__asrPipelinePromise = pipeline("automatic-speech-recognition", modelId);
  }

  return window.__asrPipelinePromise;
}

async function decodeAudio(file: File): Promise<AudioBuffer> {
  const arrayBuffer = await file.arrayBuffer();
  const audioContext = new AudioContext();
  return audioContext.decodeAudioData(arrayBuffer.slice(0));
}

function resampleTo16k(input: Float32Array, inputSampleRate: number): Float32Array {
  if (inputSampleRate === 16000) {
    return input;
  }

  const sampleRateRatio = inputSampleRate / 16000;
  const outputLength = Math.round(input.length / sampleRateRatio);
  const output = new Float32Array(outputLength);

  for (let i = 0; i < outputLength; i += 1) {
    const origin = i * sampleRateRatio;
    const lowerIndex = Math.floor(origin);
    const upperIndex = Math.min(lowerIndex + 1, input.length - 1);
    const interpolation = origin - lowerIndex;
    output[i] = input[lowerIndex] * (1 - interpolation) + input[upperIndex] * interpolation;
  }

  return output;
}

async function extractSlides(file: File, status: (message: string) => void): Promise<SlideSnapshot[]> {
  status("Analyzing video frames");
  const video = document.createElement("video");
  video.muted = true;
  video.playsInline = true;
  video.src = URL.createObjectURL(file);

  await new Promise<void>((resolve, reject) => {
    video.onloadedmetadata = () => resolve();
    video.onerror = () => reject(new Error("Unable to load video metadata"));
  });

  const canvas = document.createElement("canvas");
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Canvas context unavailable");
  }

  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;

  const step = Math.max(0.8, Math.min(2.5, video.duration / 45));
  const snapshots: SlideSnapshot[] = [];
  let previousSignature: Float32Array | null = null;
  const tolerance = 0.12;

  const computeSignature = (imageData: ImageData): Float32Array => {
    const { data } = imageData;
    const signature = new Float32Array(64);
    const blockSizeX = Math.max(1, Math.floor(imageData.width / 8));
    const blockSizeY = Math.max(1, Math.floor(imageData.height / 8));

    for (let by = 0; by < 8; by += 1) {
      for (let bx = 0; bx < 8; bx += 1) {
        let sum = 0;
        let count = 0;
        for (let y = by * blockSizeY; y < Math.min((by + 1) * blockSizeY, imageData.height); y += 1) {
          for (let x = bx * blockSizeX; x < Math.min((bx + 1) * blockSizeX, imageData.width); x += 1) {
            const idx = (y * imageData.width + x) * 4;
            const r = data[idx];
            const g = data[idx + 1];
            const b = data[idx + 2];
            const luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b;
            sum += luminance;
            count += 1;
          }
        }
        signature[by * 8 + bx] = sum / Math.max(1, count);
      }
    }

    return signature;
  };

  const signaturesSimilar = (a: Float32Array, b: Float32Array) => {
    let diff = 0;
    for (let i = 0; i < a.length; i += 1) {
      diff += Math.abs(a[i] - b[i]);
    }
    return diff / a.length < tolerance * 255;
  };

  for (let current = 0; current <= video.duration; current += step) {
    await new Promise<void>((resolve, reject) => {
      const seekHandler = () => {
        video.removeEventListener("seeked", seekHandler);
        window.clearTimeout(timeoutId);
        resolve();
      };
      video.addEventListener("seeked", seekHandler, { once: true });
      video.currentTime = Math.min(current, video.duration);
      const timeoutId = window.setTimeout(() => {
        video.removeEventListener("seeked", seekHandler);
        reject(new Error("Seek timeout"));
      }, 8000);
    }).catch(() => undefined);

    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);
    const signature = computeSignature(imageData);

    if (!previousSignature || !signaturesSimilar(previousSignature, signature)) {
      previousSignature = signature;
      snapshots.push({
        url: canvas.toDataURL("image/jpeg", 0.85),
        timestamp: video.currentTime,
        width: canvas.width,
        height: canvas.height
      });
    }
  }

  URL.revokeObjectURL(video.src);
  status(`Identified ${snapshots.length} slide${snapshots.length === 1 ? "" : "s"}`);
  return snapshots;
}

function formatTimestamp(seconds: number) {
  const mins = Math.floor(seconds / 60)
    .toString()
    .padStart(2, "0");
  const secs = Math.floor(seconds % 60)
    .toString()
    .padStart(2, "0");
  return `${mins}:${secs}`;
}

export default function Home() {
  const [videoFile, setVideoFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [slides, setSlides] = useState<SlideSnapshot[]>([]);
  const [transcript, setTranscript] = useState<string>("");
  const [documentText, setDocumentText] = useState<string>("");
  const [error, setError] = useState<string>("");
  const [duration, setDuration] = useState<number>(0);
  const videoRef = useRef<HTMLVideoElement | null>(null);

  useEffect(() => {
    if (!videoFile) {
      return () => undefined;
    }
    const url = URL.createObjectURL(videoFile);
    setVideoUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [videoFile]);

  const onVideoLoaded = useCallback(() => {
    if (videoRef.current) {
      setDuration(videoRef.current.duration || 0);
    }
  }, []);

  const handleFileChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file) {
      return;
    }
    setError("");
    setSlides([]);
    setTranscript("");
    setDocumentText("");
    setStatusMessage("");
    setVideoFile(file);
  };

  const generateReport = useCallback(async () => {
    if (!videoFile) {
      setError("Upload a video first.");
      return;
    }
    setIsProcessing(true);
    setError("");
    setStatusMessage("Loading speech model");

    try {
      const [pipelineInstance, extractedSlides, audioBuffer] = await Promise.all([
        getPipeline(),
        extractSlides(videoFile, setStatusMessage),
        decodeAudio(videoFile)
      ]);

      setSlides(extractedSlides);
      setStatusMessage("Transcribing audio track");

      const channelData = audioBuffer.numberOfChannels > 1
        ? (() => {
            const left = audioBuffer.getChannelData(0);
            const right = audioBuffer.getChannelData(1);
            const merged = new Float32Array(left.length);
            for (let i = 0; i < left.length; i += 1) {
              merged[i] = (left[i] + right[i]) / 2;
            }
            return merged;
          })()
        : audioBuffer.getChannelData(0);

      const resampled = resampleTo16k(channelData, audioBuffer.sampleRate);
      const transcription = await pipelineInstance(resampled, {
        chunk_length_s: 30,
        stride_length_s: 5,
        language: "en",
        task: "transcribe",
        return_timestamps: false,
        sampling_rate: 16000
      });

      const text = typeof transcription === "string" ? transcription : transcription?.text || "";
      setTranscript(text);

      const durationLabel = duration > 0 ? `${Math.floor(duration / 60)}m ${Math.round(duration % 60)}s` : "Unknown";
      const docSections: string[] = [];
      docSections.push(`# Video Intelligence Report\n`);
      docSections.push(`**Duration:** ${durationLabel}\n`);
      docSections.push(`\n## Transcript\n${text || "(No speech detected)"}\n`);

      if (extractedSlides.length > 0) {
        docSections.push("\n## Slide Gallery\n");
        extractedSlides.forEach((slide, index) => {
          docSections.push(`### Slide ${index + 1} — ${formatTimestamp(slide.timestamp)}\n`);
          docSections.push(`![Slide ${index + 1}](${slide.url})\n`);
        });
      } else {
        docSections.push("\n_No distinct slides were detected._\n");
      }

      setDocumentText(docSections.join("\n"));
      setStatusMessage("Report assembled");
    } catch (err: unknown) {
      console.error(err);
      setError(err instanceof Error ? err.message : "Unable to process video");
      setStatusMessage("");
    } finally {
      setIsProcessing(false);
    }
  }, [videoFile, duration]);

  const downloadDocument = () => {
    if (!documentText) {
      return;
    }
    const blob = new Blob([documentText], { type: "text/markdown" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `video-report-${Date.now()}.md`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const downloadSlides = () => {
    if (slides.length === 0) {
      return;
    }

    slides.forEach((slide, idx) => {
      const link = document.createElement("a");
      link.href = slide.url;
      link.download = `slide-${idx + 1}-${formatTimestamp(slide.timestamp)}.jpg`;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    });
  };

  const disableActions = useMemo(() => !videoFile || isProcessing, [videoFile, isProcessing]);

  return (
    <main>
      <span className="badge">Autonomous Documentation Agent</span>
      <h1>Video-to-Document Intelligence</h1>
      <p>
        Upload a lecture, presentation, or meeting recording. The agent will detect slide changes,
        capture imagery, transcribe speech, and assemble everything into a ready-to-share report.
      </p>

      <div className="section">
        <h2>1. Provide Source Video</h2>
        <input
          type="file"
          accept="video/*"
          onChange={handleFileChange}
        />
        {videoUrl && (
          <video
            ref={videoRef}
            src={videoUrl}
            controls
            onLoadedMetadata={onVideoLoaded}
          />
        )}
      </div>

      <div className="section">
        <h2>2. Generate Knowledge Pack</h2>
        <button
          className="primary"
          onClick={generateReport}
          disabled={disableActions}
        >
          {isProcessing ? "Processing…" : "Launch Agent"}
        </button>

        {statusMessage && (
          <div className="status">
            <span className="dot" />
            <span>{statusMessage}</span>
          </div>
        )}

        {error && <div className="alert">{error}</div>}
      </div>

      {slides.length > 0 && (
        <div className="section">
          <h2>Slide Snapshots</h2>
          <div className="grid slides">
            {slides.map((slide, index) => (
              <div className="slide-card" key={slide.timestamp}>
                <Image
                  src={slide.url}
                  alt={`Slide ${index + 1}`}
                  width={slide.width}
                  height={slide.height}
                  style={{ width: "100%", height: "auto" }}
                  unoptimized
                />
                <span>Timestamp {formatTimestamp(slide.timestamp)}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {(transcript || documentText) && (
        <div className="section doc-output">
          <h2>Generated Document</h2>
          <pre>{documentText}</pre>
          <div className="actions">
            <button onClick={downloadDocument} disabled={!documentText}>
              Download Markdown
            </button>
            <button onClick={downloadSlides} disabled={slides.length === 0}>
              Save Slides
            </button>
          </div>
        </div>
      )}
    </main>
  );
}
