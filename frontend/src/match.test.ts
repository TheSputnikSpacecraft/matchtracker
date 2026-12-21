import { describe, expect, it } from "vitest";
import { apply, EMPTY_MATCH, possessionShare, replayUntil } from "./match";
import type { Frame, MatchEvent, Message } from "./types";

const times = { read: 0, detect: 0, track: 0, map: 0, preview: 0, total: 10 };
const pass: MatchEvent = {
  kind: "pass", frame: 4, team: 0, from_id: 1, to_id: 2, start: { x: 0, y: 0 }, end: { x: 5, y: 0 },
};
const frame = (n: number, possession: 0 | 1 | null, events: MatchEvent[] = []): Frame => ({
  type: "frame", frame: n, video_time_s: n / 25, people: [], ball: null, possession, events, times_ms: times,
  latency_ms: 0, dropped_frames: 0,
});
const run = (messages: Message[]) => messages.reduce(apply, EMPTY_MATCH);

describe("apply", () => {
  it("counts possession and keeps every event", () => {
    const state = run([frame(0, null), frame(2, 0), frame(4, 0, [pass]), frame(6, 1)]);
    expect(state.possessionFrames).toEqual([2, 1]);
    expect(state.events).toEqual([pass]);
    expect(state.frame?.frame).toBe(6);
  });

  it("forgets the last run when a new one starts", () => {
    const state = run([
      frame(2, 0, [pass]),
      { type: "status", state: "running", match: "1", error: null },
    ]);
    expect(state.events).toEqual([]);
    expect(state.possessionFrames).toEqual([0, 0]);
    expect(state.frame).toBeNull();
  });

  it("keeps the result when a run finishes", () => {
    const state = run([frame(2, 0, [pass]), { type: "status", state: "finished", match: "1", error: null }]);
    expect(state.events).toHaveLength(1);
  });

  it("flags a server on another schema version", () => {
    const state = run([{ type: "hello", schema_version: 4, pitch_length_m: 105, pitch_width_m: 68 }]);
    expect(state.outdated).toBe(true);
  });
});

describe("possessionShare", () => {
  it("is null before anyone has had the ball", () => {
    expect(possessionShare([0, 0])).toBeNull();
    expect(possessionShare([3, 1])).toEqual([0.75, 0.25]);
  });
});

describe("replayUntil", () => {
  const hello = { type: "hello", schema_version: 5, pitch_length_m: 105, pitch_width_m: 68 } as const;
  const frames = [frame(0, 0), frame(2, 0, [pass]), frame(4, 1), frame(6, 1)];

  it("applies the frames up to the video time", () => {
    const { state, count } = replayUntil(hello, frames, 0.1, EMPTY_MATCH, -1);
    expect(count).toBe(2); // the frames at 0 and 0.08 s; the next is at 0.16 s
    expect(state.events).toEqual([pass]);
  });

  it("matches a full replay whether played forward or after seeking back", () => {
    const forward = replayUntil(hello, frames, 0.09, EMPTY_MATCH, -1);
    const further = replayUntil(hello, frames, 1, forward.state, forward.count);
    const fresh = replayUntil(hello, frames, 1, EMPTY_MATCH, -1);
    expect(further.state).toEqual(fresh.state);
    const back = replayUntil(hello, frames, 0.01, further.state, further.count);
    expect(back.count).toBe(1);
    expect(back.state.events).toEqual([]);
    expect(back.state.possessionFrames).toEqual([1, 0]);
  });
});
