import type { ExerciseConfig } from "./exercises";

export type RepState = "NEUTRAL" | "MOVING" | "AT_PEAK" | "RETURNING";
export type RepEvent =
  | { type: "rep"; peakAngle: number; durationMs: number }
  | { type: "partial"; peakAngle: number }
  | null;

/** Hysteresis state machine for movements where the angle drops from rest to a target. */
export class RepCounter {
  state: RepState = "NEUTRAL";
  reps = 0;
  partials = 0;
  lastPeak: number | null = null;
  private cfg: ExerciseConfig;
  private minAngle = 180;
  private startedAt = 0;
  private armed = false; // true once a standing position has been seen

  constructor(cfg: ExerciseConfig) {
    this.cfg = cfg;
  }

  /** Call when tracking is lost, so a half-seen movement is never counted. */
  reset(): void {
    this.state = "NEUTRAL";
    this.armed = false;
  }

  update(angle: number, tMs: number): RepEvent {
    const { restAngle, targetAngle, hysteresis: h, minRepMs, maxRepMs } = this.cfg;

    if (this.state !== "NEUTRAL" && tMs - this.startedAt > maxRepMs) {
      this.reset();
      return null;
    }

    switch (this.state) {
      case "NEUTRAL":
        if (angle >= restAngle - h) {
          this.armed = true;
        } else if (this.armed) {
          this.state = "MOVING";
          this.startedAt = tMs;
          this.minAngle = angle;
        }
        return null;

      case "MOVING":
        this.minAngle = Math.min(this.minAngle, angle);
        if (angle <= targetAngle) {
          this.state = "AT_PEAK";
        } else if (angle >= restAngle) {
          this.state = "NEUTRAL";
          if (tMs - this.startedAt >= minRepMs) {
            this.partials += 1;
            this.lastPeak = this.minAngle;
            return { type: "partial", peakAngle: this.minAngle };
          }
        }
        return null;

      case "AT_PEAK":
        this.minAngle = Math.min(this.minAngle, angle);
        if (angle > targetAngle + h) this.state = "RETURNING";
        return null;

      case "RETURNING":
        this.minAngle = Math.min(this.minAngle, angle);
        if (angle <= targetAngle) {
          this.state = "AT_PEAK";
        } else if (angle >= restAngle) {
          this.state = "NEUTRAL";
          const durationMs = tMs - this.startedAt;
          if (durationMs >= minRepMs) {
            this.reps += 1;
            this.lastPeak = this.minAngle;
            return { type: "rep", peakAngle: this.minAngle, durationMs };
          }
        }
        return null;
    }
    return null;
  }
}