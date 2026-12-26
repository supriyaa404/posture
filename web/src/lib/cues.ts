import type { RepEvent } from "./repCounter";

export type Cue = { kind: "corrective" | "positive"; text: string };

export const CUE_COOLDOWN_MS = 3000;

/**
 * Decides what may be spoken. A rep produces exactly one event, so there is
 * never more than one correction per rep. A cue that arrives too soon is
 * dropped, not queued, so feedback never refers to an old rep.
 */
export class CueManager {
  private lastAt = -Infinity;

  next(input: { event: RepEvent; goodReps: number; valid: boolean; now: number }): Cue | null {
    const { event, goodReps, valid, now } = input;
    if (!valid || !event || now - this.lastAt < CUE_COOLDOWN_MS) return null;

    let cue: Cue | null = null;
    if (event.type === "partial") cue = { kind: "corrective", text: "Go a little deeper" };
    else if (goodReps % 3 === 1) cue = { kind: "positive", text: "Good depth" }; // reps 1, 4, 7...

    if (cue) this.lastAt = now;
    return cue;
  }
}
