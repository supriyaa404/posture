import type { Landmark, NormalizedLandmark } from "@mediapipe/tasks-vision";

const RAD2DEG = 180 / Math.PI;

type P = { x: number; y: number };
const dist = (a: P, b: P) => Math.hypot(a.x - b.x, a.y - b.y);
const mid = (a: P, b: P): P => ({ x: (a.x + b.x) / 2, y: (a.y + b.y) / 2 });

/** Yaw from the 3D shoulder axis (world landmarks): 0 = facing the camera, 90 = side-on. */
export function yawFromWorld(world: Landmark[]): number | null {
  const dx = world[12].x - world[11].x;
  const dz = world[12].z - world[11].z;
  if (Math.hypot(dx, dz) < 1e-6) return null;
  return Math.atan2(Math.abs(dz), Math.abs(dx)) * RAD2DEG;
}

/** Shoulder-to-hip distance as a share of the frame height. */
export function torsoLength(lm: NormalizedLandmark[], w: number, h: number): number {
  const x = (lm[11].x + lm[12].x - lm[23].x - lm[24].x) / 2;
  const y = (lm[11].y + lm[12].y - lm[23].y - lm[24].y) / 2;
  return Math.hypot(x * w, y * h) / h;
}

/** Body width relative to torso length, in pixels. It shrinks as the user turns sideways. */
export function widthRatio(lm: NormalizedLandmark[], w: number, h: number): number | null {
  const px = (i: number): P => ({ x: lm[i].x * w, y: lm[i].y * h });
  const ls = px(11);
  const rs = px(12);
  const lh = px(23);
  const rh = px(24);
  const torso = dist(mid(ls, rs), mid(lh, rh));
  if (torso < 1e-6) return null;
  return (dist(ls, rs) + dist(lh, rh)) / 2 / torso;
}

/** Yaw from the width ratio, relative to a reference measured while facing the camera. */
export function yawFromRatio(ratio: number, refRatio: number): number {
  return Math.acos(Math.min(1, Math.max(0, ratio / refRatio))) * RAD2DEG;
}

export function median(values: number[]): number {
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}