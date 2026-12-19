import { type Frame, type Hello, type MatchEvent, type Message, SCHEMA_VERSION, type Status } from "./types";

/** Everything the page shows, built up from the messages in order. */
export interface MatchState {
  outdated: boolean;
  hello: Hello | null;
  status: Status | null;
  frame: Frame | null;
  /** Every event so far, oldest first. */
  events: MatchEvent[];
  /** Processed frames each team had the ball. */
  possessionFrames: [number, number];
}

export const EMPTY_MATCH: MatchState = {
  outdated: false,
  hello: null,
  status: null,
  frame: null,
  events: [],
  possessionFrames: [0, 0],
};

/** The state after one more message. Pure, so live and replay share it. */
export function apply(state: MatchState, message: Message): MatchState {
  switch (message.type) {
    case "hello":
      return { ...state, hello: message, outdated: message.schema_version !== SCHEMA_VERSION };
    case "status":
      // A new or stopped run must not show the last run's players or events.
      return message.state === "finished"
        ? { ...state, status: message }
        : { ...EMPTY_MATCH, hello: state.hello, outdated: state.outdated, status: message };
    case "frame": {
      const held: [number, number] = [...state.possessionFrames];
      if (message.possession !== null) held[message.possession] += 1;
      const events = message.events.length ? [...state.events, ...message.events] : state.events;
      return { ...state, frame: message, events, possessionFrames: held };
    }
  }
}

/** Share of the time each team had the ball, or null before anyone has. */
export function possessionShare([a, b]: [number, number]): [number, number] | null {
  return a + b === 0 ? null : [a / (a + b), b / (a + b)];
}
