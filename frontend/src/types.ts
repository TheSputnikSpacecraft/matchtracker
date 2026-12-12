// Mirrors src/matchtracker/engine/messages.py.
// Positions are metres from the centre spot: x to the right, y towards the camera.

export const SCHEMA_VERSION = 2;

export interface Point {
  x: number;
  y: number;
}

export interface Person extends Point {
  id: number;
  role: "player" | "goalkeeper" | "referee";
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
  times_ms: { read: number; detect: number; track: number; map: number; preview: number; total: number };
}

export interface Status {
  type: "status";
  state: "idle" | "running" | "finished" | "failed";
  match: string | null;
  error: string | null;
}

export type Message = Hello | Frame | Status;
