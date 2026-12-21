import type { ReactNode } from "react";
import { Feed, Scoreboard } from "./Events";
import type { MatchState } from "./match";
import { Pitch } from "./Pitch";

// SoccerTrack clips run at 25 frames a second; events carry frame numbers.
export const FPS = 25;

function Key() {
  return (
    <ul className="key" aria-label="Colour key">
      <li><span className="chip team-0" /> Team A</li>
      <li><span className="chip team-1" /> Team B</li>
      <li><span className="chip goalkeeper" /> Goalkeeper (ringed)</li>
      <li><span className="chip referee" /> Referee</li>
      <li><span className="chip" /> Team not known yet</li>
      <li><span className="chip ball" /> Ball</li>
      <li><span className="arrow" /> Pass (dashed: intercepted)</li>
    </ul>
  );
}

/** The match centre, the same for live and replay: video and pitch map beside the numbers. */
export function MatchView({ state, video, stats }: { state: MatchState; video: ReactNode; stats: ReactNode }) {
  return (
    <div className="layout">
      <div className="stage">
        <section className="card flush" aria-label="Match video">{video}</section>
        <section className="card" aria-label="Pitch map">
          <div className="card-head">
            <h2>Pitch map</h2>
            <span className="small muted">Positions in metres, from our detector and tracker</span>
          </div>
          <Pitch hello={state.hello} frame={state.frame} events={state.events} fps={FPS} />
          <Key />
        </section>
      </div>
      <aside className="side">
        <Scoreboard events={state.events} frames={state.possessionFrames} />
        <section className="card" aria-label="Numbers">
          <h2>Numbers</h2>
          <dl className="stats">{stats}</dl>
        </section>
        <Feed events={state.events} fps={FPS} />
      </aside>
    </div>
  );
}

/** One number in the "Numbers" card. */
export function Stat({ label, value }: { label: string; value: ReactNode }) {
  return (
    <div>
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

export function Credit() {
  return (
    <footer>
      Video: <a href="https://huggingface.co/datasets/atomscott/soccertrack-v2">SoccerTrack v2</a>,{" "}
      <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, with boxes added. Code:{" "}
      AGPL-3.0.
    </footer>
  );
}
