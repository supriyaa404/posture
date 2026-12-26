import type { Landmark, NormalizedLandmark } from "@mediapipe/tasks-vision";
import type { ExerciseConfig, Side } from "./exercises";
import { checkFraming, type Framing } from "./framing";
import { measure, pickSide } from "./measure";
import { median, widthRatio, yawFromRatio, yawFromWorld } from "./orientation";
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
  calibration: "collecting" | "done" | null;
  event: RepEvent;
};

const CALIBRATION_FRAMES = 30;

/**
 * Everything that happens to one frame of landmarks. No camera and no React,
 * so the live view and a replayed recording run exactly the same code.
 */
export class FrameProcessor {
  readonly counter: RepCounter;
  private cfg: ExerciseConfig;
  private ema = new Ema();
  private side: Side | null = null;
  private calibration: number[] | null = null; // width ratios collected while facing the camera
  private refRatio: number | null = null;

  constructor(cfg: ExerciseConfig) {
    this.cfg = cfg;
    this.counter = new RepCounter(cfg);
  }

  startCalibration(): void {
    this.calibration = [];
  }

  process({ t, landmarks: lm, world, width, height }: Frame): FrameResult {
    const result: FrameResult = {
      person: false,
      side: this.side,
      angle: null,
      framing: { ok: false, message: "No person detected" },
      viewOk: false,
      yawWorld: null,
      yawRatio: null,
      calibration: null,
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
    if (this.calibration && ratio !== null) {
      this.calibration.push(ratio);
      result.calibration = "collecting";
      if (this.calibration.length >= CALIBRATION_FRAMES) {
        this.refRatio = median(this.calibration);
        this.calibration = null;
        result.calibration = "done";
      }
    }

    // Gating uses the world yaw. Switch to yawRatio if the experiment shows it is better.
    const [minYaw, maxYaw] = this.cfg.viewWindow;
    const viewOk = yawWorld !== null && yawWorld >= minYaw && yawWorld <= maxYaw;

    const { angle } = measure(lm, this.cfg, side, width, height);
    if (angle !== null) {
      result.angle = this.ema.update(angle);
      if (framing.ok && viewOk) result.event = this.counter.update(result.angle, t);
      else this.counter.reset();
    }

    return {
      ...result,
      person: true,
      side,
      framing,
      viewOk,
      yawWorld,
      yawRatio:
        this.refRatio !== null && ratio !== null ? yawFromRatio(ratio, this.refRatio) : null,
    };
  }
}
