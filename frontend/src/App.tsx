import { Live } from "./Live";
import { Replay } from "./Replay";

// Set when built with `npm run build:replay` (frontend/.env.replay): a static site that plays a
// recording, with no server.
const REPLAY_MATCH = import.meta.env.VITE_REPLAY_MATCH as string | undefined;

export function App() {
  return REPLAY_MATCH ? <Replay match={REPLAY_MATCH} /> : <Live />;
}
