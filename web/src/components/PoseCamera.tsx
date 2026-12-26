import { useCallback, useEffect, useRef, useState } from "react";
import { DrawingUtils, PoseLandmarker } from "@mediapipe/tasks-vision";
import { createPoseLandmarker } from "../lib/pose";
import { SQUAT } from "../lib/exercises";
import { FrameProcessor } from "../lib/pipeline";
import { CueManager } from "../lib/cues";
import { Announcer } from "../lib/announcer";
import { SetupFlow, STEPS, type SetupStep } from "../lib/setup";
import { cancelSpeech, isSpeaking, speak } from "../lib/speech";

type Status = "idle" | "loading" | "running" | "error";

const STEP_TITLES: Record<SetupStep, string> = {
  tips: "Camera placement",
  framing: "Get in the frame",
  neutral: "Face the camera",
  orientation: "Turn sideways",
  pain: "Pain check",
  countdown: "Get ready",
  live: "Exercise",
};

// Skip face landmarks (0-10): we only need the body.
const BODY_CONNECTIONS = PoseLandmarker.POSE_CONNECTIONS.filter((c) => c.start > 10 && c.end > 10);
const fmt = (v: number | null) => (v === null ? "-" : String(Math.round(v)));

function friendlyError(e: unknown): string {
  if (e instanceof DOMException) {
    if (e.name === "NotAllowedError")
      return "Camera permission was denied. Allow camera access in the address bar and try again.";
    if (e.name === "NotFoundError") return "No camera found.";
    if (e.name === "NotReadableError") return "The camera is being used by another app.";
  }
  return e instanceof Error ? e.message : "Something went wrong.";
}

export default function PoseCamera() {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const hudRef = useRef<HTMLPreElement>(null);
  const captionRef = useRef<HTMLParagraphElement>(null);
  const landmarkerRef = useRef<PoseLandmarker | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const handleRef = useRef<number | null>(null);
  const runningRef = useRef(false);
  const lastTsRef = useRef(0);
  const statsRef = useRef({ frames: 0, detectMs: 0, since: 0 });
  const flowRef = useRef<SetupFlow | null>(null);

  const mutedRef = useRef(false);

  const [muted, setMuted] = useState(false);
  const [step, setStep] = useState<SetupStep>("tips");
  const [status, setStatus] = useState<Status>("idle");
  const [error, setError] = useState("");
  const [aspect, setAspect] = useState(16 / 9);
  const [stats, setStats] = useState({ fps: 0, detectMs: 0 });

  const stop = useCallback(() => {
    runningRef.current = false;
    cancelSpeech();
    const video = videoRef.current;
    if (video && handleRef.current !== null) {
      video.cancelVideoFrameCallback(handleRef.current);
    }
    handleRef.current = null;
    streamRef.current?.getTracks().forEach((t) => t.stop());
    streamRef.current = null;
    if (video) video.srcObject = null;
    setStatus("idle");
  }, []);

  useEffect(() => {
    return () => {
      stop();
      landmarkerRef.current?.close();
      landmarkerRef.current = null;
    };
  }, [stop]);

  const start = async () => {
    setStatus("loading");
    setError("");
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
        audio: false,
      });
      streamRef.current = stream;

      const video = videoRef.current!;
      const canvas = canvasRef.current!;
      video.srcObject = stream;
      await video.play();
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      setAspect(video.videoWidth / video.videoHeight);

      landmarkerRef.current ??= await createPoseLandmarker();
      const landmarker = landmarkerRef.current;
      const ctx = canvas.getContext("2d")!;
      const drawing = new DrawingUtils(ctx);

      // Per-session state lives in the processor, not in React state.
      const processor = new FrameProcessor(SQUAT);
      const flow = new SetupFlow(SQUAT);
      flowRef.current = flow;
      setStep("tips");
      const announcer = new Announcer();
      let shownStep: SetupStep = "tips";
      let lastCount = "";
      const counter = processor.counter;
      let notice = { text: "", until: 0 };
      const cues = new CueManager();
      let voiceName = "-";

      runningRef.current = true;
      lastTsRef.current = 0;
      statsRef.current = { frames: 0, detectMs: 0, since: performance.now() };
      setStatus("running");

      const loop: VideoFrameRequestCallback = (now) => {
        if (!runningRef.current) return;
        if (now > lastTsRef.current) {
          lastTsRef.current = now;
          const t0 = performance.now();
          const result = landmarker.detectForVideo(video, now);
          const t1 = performance.now();

          ctx.clearRect(0, 0, canvas.width, canvas.height);
          const lm = result.landmarks[0];
          if (lm) {
            drawing.drawConnectors(lm, BODY_CONNECTIONS, { color: "#00e676", lineWidth: 4 });
            drawing.drawLandmarks(lm.slice(11), { color: "#ff1744", radius: 4 });
          }

          const live = flow.step === "live";
          const r = processor.process(
            {
              t: now,
              landmarks: lm,
              world: result.worldLandmarks[0],
              width: video.videoWidth,
              height: video.videoHeight,
            },
            live,
          );
          const instruction = flow.update(r, now);
          if (flow.refRatio !== null) processor.setReference(flow.refRatio);
          if (flow.step !== shownStep) {
            shownStep = flow.step;
            setStep(flow.step);
          }

          if (r.event?.type === "partial") notice = { text: "Go a little deeper", until: now + 2500 };
          if (r.event?.type === "rep") notice = { text: `Rep ${counter.reps}`, until: now + 1500 };

          const cue = cues.next({
            event: r.event,
            goodReps: counter.reps,
            valid: r.framing.ok && r.viewOk,
            now,
          });
          if (cue) {
            // The caption shows even when muted or when the device has no voice.
            if (cue.kind === "positive") notice.text = `Rep ${counter.reps}: ${cue.text}`;
            if (!mutedRef.current) voiceName = speak(cue.text) ?? voiceName;
          }

          const angleText = r.angle === null ? "-" : `${Math.round(r.angle)}° (${r.side})`;
          const yawText = r.person ? `${fmt(r.yawWorld)}° world / ${fmt(r.yawRatio)}° ratio` : "-";
          const viewText = !r.person ? "-" : !r.framing.ok ? "fix framing" : r.viewOk ? "OK" : "turn sideways";
          const condition = !live
            ? instruction
            : !r.framing.ok
              ? r.framing.message
              : !r.viewOk
                ? "Turn sideways to the camera."
                : "";

          // Say instructions aloud; the countdown numbers are said as soon as they change.
          if (!mutedRef.current) {
            if (/^([123]|Start\.)$/.test(condition)) {
              if (condition !== lastCount) voiceName = speak(condition, true) ?? voiceName;
              lastCount = condition;
            } else {
              lastCount = "";
              const say = announcer.next(condition, now, isSpeaking());
              if (say) voiceName = speak(say) ?? voiceName;
            }
          }

          // Update the HUD directly in the DOM: no React re-render per frame.
          if (hudRef.current) {
            hudRef.current.textContent =
              `${SQUAT.label}: ${angleText}\n` +
              `State: ${counter.state}\n` +
              `Reps: ${counter.reps}   Partial: ${counter.partials}\n` +
              `Last depth: ${counter.lastPeak === null ? "-" : Math.round(counter.lastPeak) + "°"}\n` +
              `Yaw: ${yawText}\n` +
              `View: ${viewText}\n` +
              `Voice: ${voiceName}`;
          }
          if (captionRef.current) {
            captionRef.current.textContent = condition || (now < notice.until ? notice.text : "");
          }

          const s = statsRef.current;
          s.frames += 1;
          s.detectMs += t1 - t0;
          if (t1 - s.since >= 1000) {
            setStats({
              fps: Math.round((s.frames * 1000) / (t1 - s.since)),
              detectMs: Math.round((s.detectMs / s.frames) * 10) / 10,
            });
            statsRef.current = { frames: 0, detectMs: 0, since: t1 };
          }
        }
        handleRef.current = video.requestVideoFrameCallback(loop);
      };
      handleRef.current = video.requestVideoFrameCallback(loop);
    } catch (e) {
      stop();
      setStatus("error");
      setError(friendlyError(e));
    }
  };

  return (
    <div className="pose-camera">
      <div className="layout">
        <div className="stage" style={{ aspectRatio: aspect }}>
          <video ref={videoRef} playsInline muted />
          <canvas ref={canvasRef} />
        </div>
        <aside>
          {status === "running" && step !== "live" && (
            <h2>
              Step {STEPS.indexOf(step) + 1} of {STEPS.length - 1}: {STEP_TITLES[step]}
            </h2>
          )}
          <pre ref={hudRef} className="hud" hidden={step !== "live"} />
          <p ref={captionRef} className="caption" />
          {status === "running" && step === "tips" && (
            <button onClick={() => flowRef.current?.finishTips()}>Next</button>
          )}
          {status === "running" && step === "pain" && (
            <div className="pain">
              {Array.from({ length: 11 }, (_, n) => (
                <button key={n} onClick={() => flowRef.current?.answerPain(n)}>
                  {n}
                </button>
              ))}
            </div>
          )}
        </aside>
      </div>
      <div className="controls">
        {status === "running" ? (
          <button onClick={stop}>Stop</button>
        ) : (
          <button onClick={start} disabled={status === "loading"}>
            {status === "loading" ? "Loading…" : "Start camera"}
          </button>
        )}
        {status === "running" && (
          <>
            <button
              onClick={() => {
                mutedRef.current = !mutedRef.current;
                setMuted(mutedRef.current);
                if (mutedRef.current) cancelSpeech();
              }}
            >
              {muted ? "Unmute voice" : "Mute voice"}
            </button>
            <span>
              {stats.fps} FPS · detect {stats.detectMs} ms
            </span>
          </>
        )}
      </div>
      {error && <p className="error">{error}</p>}
    </div>
  );
}