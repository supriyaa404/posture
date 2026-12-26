import type { ExerciseConfig } from "./exercises";
import { median } from "./orientation";
import type { FrameResult } from "./pipeline";

export const STEPS = ["tips", "framing", "neutral", "orientation", "pain", "countdown", "live"] as const;
export type SetupStep = (typeof STEPS)[number];

export const FRAMING_HOLD_MS = 1000;
export const NEUTRAL_HOLD_MS = 2000;
export const ORIENTATION_HOLD_MS = 1000;
export const COUNTDOWN_MS = 3000;
const FACING_MAX_YAW = 20;
const STILL_TOLERANCE = 0.03; // hip movement, as a share of the frame

export const TIPS =
  "Put the laptop at hip height, 2 to 2.5 metres away. Use light from the front, fitted clothing and a clear floor.";

/** The guided steps before the live view. No step can be skipped. */
export class SetupFlow {
  step: SetupStep = "tips";
  refRatio: number | null = null;
  refTorso: number | null = null;
  signature: { yaw: number; torso: number } | null = null;
  pain: number | null = null;

  private cfg: ExerciseConfig;
  private heldSince: number | null = null;
  private anchor: { x: number; y: number } | null = null;
  private ratios: number[] = [];
  private torsos: number[] = [];
  private yaws: number[] = [];

  constructor(cfg: ExerciseConfig) {
    this.cfg = cfg;
  }

  finishTips(): void {
    if (this.step === "tips") this.go("framing");
  }

  answerPain(level: number): void {
    if (this.step !== "pain" || !Number.isInteger(level) || level < 0 || level > 10) return;
    this.pain = level;
    this.go("countdown");
  }

  /** Feed one processed frame. Returns the instruction to show (and say). */
  update(r: FrameResult, t: number): string {
    if (this.step === "tips") return TIPS;
    if (this.step === "pain") return "Come to the laptop and choose your pain level, from 0 to 10.";
    if (this.step === "live") return "";
    if (!r.framing.ok) return this.fail(r.framing.message);

    switch (this.step) {
      case "framing":
        if (this.held(t, FRAMING_HOLD_MS)) this.go("neutral");
        return "Good. Stay where you are.";

      case "neutral": {
        if (r.yawWorld === null || r.yawWorld > FACING_MAX_YAW) return this.fail("Face the camera.");
        if (!r.hip || r.ratio === null || r.torso === null) return this.fail("Stand where I can see you.");
        const a = this.anchor;
        if (a && Math.hypot(r.hip.x - a.x, r.hip.y - a.y) > STILL_TOLERANCE)
          return this.fail("Hold still.");
        this.anchor ??= r.hip;
        this.ratios.push(r.ratio);
        this.torsos.push(r.torso);
        if (this.held(t, NEUTRAL_HOLD_MS)) {
          this.refRatio = median(this.ratios);
          this.refTorso = median(this.torsos);
          this.go("orientation");
        }
        return "Face the camera and hold still.";
      }

      case "orientation": {
        const hint = this.turnHint(r);
        if (hint) return this.fail(hint);
        this.yaws.push(r.yawWorld!);
        if (this.held(t, ORIENTATION_HOLD_MS)) {
          this.signature = { yaw: median(this.yaws), torso: this.refTorso! };
          this.go("pain");
        }
        return "Good. Hold that position.";
      }

      case "countdown": {
        const hint = this.turnHint(r);
        if (hint) return this.fail(hint);
        this.heldSince ??= t;
        const left = COUNTDOWN_MS - (t - this.heldSince);
        if (left <= 0) {
          this.go("live");
          return "Start.";
        }
        return String(Math.ceil(left / 1000));
      }
    }
  }

  private turnHint(r: FrameResult): string | null {
    if (r.viewOk) return null;
    if (r.yawWorld === null) return "Stand where I can see you.";
    return r.yawWorld < this.cfg.viewWindow[0]
      ? "Turn more sideways."
      : "Turn back toward the camera.";
  }

  private held(t: number, ms: number): boolean {
    this.heldSince ??= t;
    return t - this.heldSince >= ms;
  }

  private fail(message: string): string {
    this.clearHold();
    return message;
  }

  private go(step: SetupStep): void {
    this.step = step;
    this.clearHold();
  }

  private clearHold(): void {
    this.heldSince = null;
    this.anchor = null;
    this.ratios = [];
    this.torsos = [];
    this.yaws = [];
  }
}
