// Mirrors src/matchtracker/engine/messages.py.
// Positions are metres from the centre spot: x to the right, y towards the camera.

export const SCHEMA_VERSION = 5;

export type Team = 0 | 1;

export interface Point {
  x: number;
  y: number;
}

export interface Person extends Point {
  id: number;
  role: "player" | "goalkeeper" | "referee";
  /** Which group is 0 is arbitrary. null for referees, and before the teams are learnt. */
  team: Team | null;
}

/** The ball moving from one player to another: a teammate (pass) or not (interception). */
export interface MatchEvent {
  kind: "pass" | "interception";
  /** When it left from_id. Earlier than the frame that reports it. */
  frame: number;
  /** The team that had the ball. */
  team: Team;
  from_id: number;
  to_id: number;
  start: Point;
  end: Point;
}

export interface Hello {
  type: "hello";
  schema_version: number;
  pitch_length_m: number;
  pitch_width_m: number;
}

export interface Frame {
  type: "frame";
  frame: number;
  video_time_s: number;
  people: Person[];
  ball: Point | null;
  possession: Team | null;
  events: MatchEvent[];
  // The rest are sent live and left out of recordings.
  times_ms?: { read: number; detect: number; track: number; map: number; preview: number; total: number };
  /** From reading the frame to this message being ready, before the ball delay. */
  latency_ms?: number;
  /** Frames skipped so far because vision fell behind the video. */
  dropped_frames?: number;
}

export interface Status {
  type: "status";
  state: "idle" | "running" | "finished" | "failed";
  match: string | null;
  error: string | null;
}

export type Message = Hello | Frame | Status;
