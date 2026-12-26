import { describe, expect, it } from "vitest";
import { Announcer } from "./announcer";
import { SQUAT } from "./exercises";
import type { FrameResult } from "./pipeline";
import { SetupFlow } from "./setup";

const result = (over: Partial<FrameResult> = {}): FrameResult => ({
  person: true,
  side: "left",
  angle: 175,
  framing: { ok: true, message: "" },
  viewOk: false,
  yawWorld: 5,
  yawRatio: null,
  ratio: 0.6,
  torso: 0.3,
  hip: { x: 0.5, y: 0.5 },
  event: null,
  ...over,
});
const sideOn = result({ viewOk: true, yawWorld: 75 });

/** Feed the same frame every 100 ms from `from` to `to`. */
function feed(f: SetupFlow, r: FrameResult, from: number, to: number) {
  let message = "";
  for (let t = from; t <= to; t += 100) message = f.update(r, t);
  return message;
}

describe("SetupFlow", () => {
  it("passes through every step in order", () => {
    const f = new SetupFlow(SQUAT);
    feed(f, sideOn, 0, 9000);
    expect(f.step).toBe("tips");
    f.finishTips();
    feed(f, result(), 0, 1000);
    expect(f.step).toBe("neutral");
    feed(f, result(), 2000, 4000);
    expect(f.step).toBe("orientation");
    expect(f.refRatio).toBeCloseTo(0.6);
    feed(f, sideOn, 5000, 6000);
    expect(f.step).toBe("pain");
    expect(f.signature).toEqual({ yaw: 75, torso: 0.3 });
    feed(f, sideOn, 7000, 12000);
    expect(f.step).toBe("pain");
    f.answerPain(2);
    feed(f, sideOn, 13000, 16000);
    expect(f.step).toBe("live");
  });

  const atNeutral = () => {
    const f = new SetupFlow(SQUAT);
    f.finishTips();
    feed(f, result(), 0, 1000);
    return f;
  };

  it("shows the framing message and does not advance", () => {
    const f = new SetupFlow(SQUAT);
    f.finishTips();
    const bad = result({ framing: { ok: false, message: "Step back." } });
    expect(feed(f, bad, 0, 5000)).toBe("Step back.");
    expect(f.step).toBe("framing");
  });

  it("restarts the hold when the person moves or turns", () => {
    const f = atNeutral();
    feed(f, result(), 2000, 3500);
    expect(f.update(result({ hip: { x: 0.6, y: 0.5 } }), 3600)).toBe("Hold still.");
    feed(f, result(), 3700, 5000);
    expect(f.step).toBe("neutral");
    expect(f.update(sideOn, 5100)).toBe("Face the camera.");
  });

  it("says which way to turn", () => {
    const f = atNeutral();
    feed(f, result(), 2000, 4000);
    expect(f.update(result({ yawWorld: 30 }), 5000)).toBe("Turn more sideways.");
    expect(f.update(result({ yawWorld: 95 }), 5100)).toBe("Turn back toward the camera.");
  });
});

describe("Announcer", () => {
  it("waits, speaks once, then repeats only occasionally", () => {
    const a = new Announcer();
    expect(a.next("Step back.", 0)).toBeNull();
    expect(a.next("Step back.", 1500)).toBe("Step back.");
    expect(a.next("Step back.", 5000)).toBeNull();
    expect(a.next("Step back.", 9500)).toBe("Step back.");
  });
  it("ignores flicker and waits while the voice is busy", () => {
    const a = new Announcer();
    a.next("Step back.", 0);
    expect(a.next("", 1000)).toBeNull();
    expect(a.next("Step back.", 2000)).toBeNull();
    expect(a.next("Step back.", 3600, true)).toBeNull();
    expect(a.next("Step back.", 3700)).toBe("Step back.");
  });
});
