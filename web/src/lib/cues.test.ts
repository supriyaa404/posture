import { describe, expect, it } from "vitest";
import { CueManager } from "./cues";
import type { RepEvent } from "./repCounter";
import { pickVoice } from "./speech";

const rep: RepEvent = { type: "rep", peakAngle: 90, durationMs: 2000 };
const partial: RepEvent = { type: "partial", peakAngle: 140 };

describe("CueManager", () => {
  it("praises the first good rep and then every third", () => {
    const m = new CueManager();
    const spoken = [1, 2, 3, 4, 5, 6, 7].filter((n) =>
      m.next({ event: rep, goodReps: n, valid: true, now: n * 5000 }),
    );
    expect(spoken).toEqual([1, 4, 7]);
  });

  it("corrects a partial rep", () => {
    const cue = new CueManager().next({ event: partial, goodReps: 0, valid: true, now: 0 });
    expect(cue).toEqual({ kind: "corrective", text: "Go a little deeper" });
  });

  it("waits at least 3 seconds between cues", () => {
    const m = new CueManager();
    const at = (now: number) => m.next({ event: partial, goodReps: 0, valid: true, now });
    expect(at(1000)).not.toBeNull();
    expect(at(3999)).toBeNull();
    expect(at(4000)).not.toBeNull();
  });

  it("stays quiet when the view is invalid or nothing happened", () => {
    const m = new CueManager();
    expect(m.next({ event: partial, goodReps: 0, valid: false, now: 0 })).toBeNull();
    expect(m.next({ event: null, goodReps: 0, valid: true, now: 0 })).toBeNull();
  });
});

describe("pickVoice", () => {
  const voice = (name: string, lang: string, localService = true) =>
    ({ name, lang, localService }) as SpeechSynthesisVoice;

  it("prefers an English voice installed on the device", () => {
    const voices = [voice("Hindi", "hi-IN"), voice("Online", "en-US", false), voice("Local", "en-IN")];
    expect(pickVoice(voices)?.name).toBe("Local");
  });
  it("returns null when there is no English voice", () => {
    expect(pickVoice([voice("Hindi", "hi-IN")])).toBeNull();
  });
});
