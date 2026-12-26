import { describe, expect, it } from "vitest";
import { SQUAT } from "./exercises";
import { FrameProcessor, type Frame } from "./pipeline";

const SIZE = 1000;
const pt = (x: number, y: number, z = 0) => ({ x, y, z, visibility: 1 });

/** A made-up person with the given knee angle, seen side-on or from the front. */
function frame(t: number, kneeDeg: number, view: "side" | "front" = "side"): Frame {
  const landmarks = Array.from({ length: 33 }, () => pt(0.5, 0.5));
  const rad = (kneeDeg * Math.PI) / 180;
  for (const [shoulder, hip, knee, ankle] of [
    [11, 23, 25, 27],
    [12, 24, 26, 28],
  ]) {
    landmarks[shoulder] = pt(0.5, 0.2);
    landmarks[hip] = pt(0.5, 0.4);
    landmarks[knee] = pt(0.5, 0.6);
    landmarks[ankle] = pt(0.5 + 0.2 * Math.sin(rad), 0.6 - 0.2 * Math.cos(rad));
  }
  const world = Array.from({ length: 33 }, () => pt(0, 0));
  world[11] = view === "side" ? pt(0, 0, 0.2) : pt(0.2, 0);
  world[12] = view === "side" ? pt(0, 0, -0.2) : pt(-0.2, 0);
  return { t, landmarks, world, width: SIZE, height: SIZE };
}

const hold = (a: number) => Array.from({ length: 8 }, () => a);
const SQUAT_ANGLES = [...hold(175), ...hold(130), ...hold(90), ...hold(130), ...hold(175)];

function play(p: FrameProcessor, view: "side" | "front" = "side", start = 0) {
  return SQUAT_ANGLES.map((a, i) => p.process(frame(start + i * 100, a, view)));
}

describe("FrameProcessor", () => {
  it("counts a squat seen side-on", () => {
    const p = new FrameProcessor(SQUAT);
    const events = play(p).flatMap((r) => (r.event ? [r.event.type] : []));
    expect(events).toEqual(["rep"]);
    expect(p.counter.reps).toBe(1);
  });

  it("does not count from the front", () => {
    const p = new FrameProcessor(SQUAT);
    expect(play(p, "front").every((r) => !r.viewOk)).toBe(true);
    expect(p.counter.reps).toBe(0);
  });

  it("reports when nobody is detected", () => {
    const p = new FrameProcessor(SQUAT);
    const r = p.process({ ...frame(0, 175), landmarks: undefined, world: undefined });
    expect(r.person).toBe(false);
    expect(r.framing.message).toBe("No person detected");
  });

  it("finishes calibration after 30 frames", () => {
    const p = new FrameProcessor(SQUAT);
    const f = frame(0, 175);
    f.landmarks![11] = pt(0.4, 0.2);
    f.landmarks![12] = pt(0.6, 0.2);
    p.startCalibration();
    const results = Array.from({ length: 30 }, (_, i) => p.process({ ...f, t: i * 100 }));
    expect(results[28].calibration).toBe("collecting");
    expect(results[29].calibration).toBe("done");
    expect(results[29].yawRatio).toBeCloseTo(0);
  });
});
