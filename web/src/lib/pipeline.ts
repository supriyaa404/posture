import type { Landmark, NormalizedLandmark } from "@mediapipe/tasks-vision";
import type { ExerciseConfig, Side } from "./exercises";
import { checkFraming, type Framing } from "./framing";
import { measure, pickSide } from "./measure";
import { torsoLength, widthRatio, yawFromRatio, yawFromWorld } from "./orientation";
import { RepCounter, type RepEvent } from "./repCounter";
import { Ema } from "./smoothing";

export type Frame = {
  t: number; // ms
  landmarks: NormalizedLandmark[] | undefined; // undefined when nobody is detected
  world: Landmark[] | undefined;
  width: number;
  height: number;
};

export type FrameResult = {
  person: boolean;
  side: Side | null;
  angle: number | null; // smoothed
  framing: Framing;
  viewOk: boolean;
  yawWorld: number | null;
  yawRatio: number | null;
  ratio: number | null; // body width relative to torso length
  torso: number | null;
  hip: { x: number; y: number } | null; // mid-hip, 0 to 1
  event: RepEvent;
};

/**
 * Everything that happens to one frame of landmarks. No camera and no React,
 * so the live view and a replayed recording run exactly the same code.
 */
export class FrameProcessor {
  readonly counter: RepCounter;
  private cfg: ExerciseConfig;
  private ema = new Ema();
  private side: Side | null = null;
  private refRatio: number | null = null;

  constructor(cfg: ExerciseConfig) {
    this.cfg = cfg;
    this.counter = new RepCounter(cfg);
  }

  /** Body-width ratio measured while facing the camera, used for the ratio-based yaw. */
  setReference(ratio: number): void {
    this.refRatio = ratio;
  }

  process({ t, landmarks: lm, world, width, height }: Frame, count = true): FrameResult {
    const result: FrameResult = {
      person: false,
      side: this.side,
      angle: null,
      framing: { ok: false, message: "No person detected" },
      viewOk: false,
      yawWorld: null,
      yawRatio: null,
      ratio: null,
      torso: null,
      hip: null,
      event: null,
    };
    if (!lm) {
      this.counter.reset();
      this.ema.reset();
      return result;
    }

    const side = pickSide(lm, this.cfg, this.side);
    if (side !== this.side) this.ema.reset();
    this.side = side;

    const framing = checkFraming(lm, [...this.cfg.joints[side], 11, 12, 23, 24]);

    // Two ways to estimate the viewing angle (compared in the yaw experiment).
    const yawWorld = world ? yawFromWorld(world) : null;
    const ratio = widthRatio(lm, width, height);
    // Gating uses the world yaw. Switch to yawRatio if the experiment shows it is better.
    const [minYaw, maxYaw] = this.cfg.viewWindow;
    const viewOk = yawWorld !== null && yawWorld >= minYaw && yawWorld <= maxYaw;

    const { angle } = measure(lm, this.cfg, side, width, height);
    if (angle !== null) {
      result.angle = this.ema.update(angle);
      if (count && framing.ok && viewOk) result.event = this.counter.update(result.angle, t);
      else this.counter.reset();
    }

    return {
      ...result,
      person: true,
      side,
      framing,
      viewOk,
      yawWorld,
      ratio,
      torso: torsoLength(lm, width, height),
      hip: { x: (lm[23].x + lm[24].x) / 2, y: (lm[23].y + lm[24].y) / 2 },
      yawRatio:
        this.refRatio !== null && ratio !== null ? yawFromRatio(ratio, this.refRatio) : null,
    };
  }
}
