import { Events } from "./Events";
import type { MatchState } from "./match";
import { Pitch } from "./Pitch";

// SoccerTrack clips run at 25 frames a second; events carry frame numbers.
export const FPS = 25;

/** The pitch map, colour key and event panel: the same for live and replay. */
export function MatchView({ state }: { state: MatchState }) {
  return (
    <>
      <Pitch hello={state.hello} frame={state.frame} events={state.events} fps={FPS} />
      <ul className="key" aria-label="Colour key">
        <li><span className="dot team-0" /> Team A</li>
        <li><span className="dot team-1" /> Team B</li>
        <li><span className="dot goalkeeper team-0" /> Goalkeeper (ringed)</li>
        <li><span className="dot referee" /> Referee</li>
        <li><span className="dot" /> Team not known yet</li>
        <li><span className="arrow" /> Pass (dashed: intercepted)</li>
      </ul>
      <Events events={state.events} frames={state.possessionFrames} fps={FPS} />
    </>
  );
}

export function Credit() {
  return (
    <footer>
      Video: <a href="https://huggingface.co/datasets/atomscott/soccertrack-v2">SoccerTrack v2</a>,{" "}
      <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, with boxes added.
    </footer>
  );
}
