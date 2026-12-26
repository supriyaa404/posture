import { describe, expect, it } from "vitest";
import { jointAngle } from "./geometry";
import { RepCounter } from "./repCounter";
import { SQUAT } from "./exercises";

function run(counter: RepCounter, angles: number[], dt = 200) {
  angles.forEach((a, i) => counter.update(a, i * dt));
}

describe("jointAngle", () => {
  it("returns 90 for a right angle", () => {
    expect(jointAngle({ x: 0, y: 1 }, { x: 0, y: 0 }, { x: 1, y: 0 })).toBeCloseTo(90);
  });
  it("returns 180 for a straight line", () => {
    expect(jointAngle({ x: -1, y: 0 }, { x: 0, y: 0 }, { x: 1, y: 0 })).toBeCloseTo(180);
  });
  it("returns null for coincident points", () => {
    expect(jointAngle({ x: 0, y: 0 }, { x: 0, y: 0 }, { x: 1, y: 0 })).toBeNull();
  });
});

describe("RepCounter (squat)", () => {
  const down = [170, 160, 150, 140, 130, 120, 110, 100, 95, 90];
  const up = [95, 100, 110, 120, 130, 140, 150, 160, 170];

  it("counts a full repetition", () => {
    const c = new RepCounter(SQUAT);
    run(c, [175, ...down, ...up, 175]);
    expect(c.reps).toBe(1);
    expect(c.partials).toBe(0);
  });

  it("flags a partial repetition", () => {
    const c = new RepCounter(SQUAT);
    run(c, [175, 165, 150, 145, 140, 142, 148, 155, 165, 175]);
    expect(c.reps).toBe(0);
    expect(c.partials).toBe(1);
  });

  it("ignores jitter around the rest angle", () => {
    const c = new RepCounter(SQUAT);
    run(c, [175, 158, 162, 157, 163, 175]);
    expect(c.reps).toBe(0);
    expect(c.partials).toBe(0);
  });

  it("does not count a squat first seen at the bottom", () => {
    const c = new RepCounter(SQUAT);
    run(c, [...up, 175]);
    expect(c.reps).toBe(0);
  });

  it("does not count a squat interrupted by lost tracking", () => {
    const c = new RepCounter(SQUAT);
    run(c, [175, 140, 120]);
    c.reset();
    run(c, [...up, 175]);
    expect(c.reps).toBe(0);
    run(c, [175, ...down, ...up, 175]);
    expect(c.reps).toBe(1);
  });
});
