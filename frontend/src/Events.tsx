import { possessionShare } from "./match";
import type { MatchEvent, Team } from "./types";

const TEAM_NAME = ["Team A", "Team B"] as const;
const FEED_LENGTH = 8;

export const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;

function Possession({ frames }: { frames: [number, number] }) {
  const share = possessionShare(frames);
  if (!share) return <p className="muted">Possession: nobody has had the ball yet.</p>;
  const percent = share.map((s) => Math.round(s * 100));
  return (
    <div className="possession">
      <div className="labels">
        <span>{TEAM_NAME[0]} {percent[0]}%</span>
        <span>Possession</span>
        <span>{percent[1]}% {TEAM_NAME[1]}</span>
      </div>
      <div className="bar" role="img" aria-label={`Possession: ${TEAM_NAME[0]} ${percent[0]}%, ${TEAM_NAME[1]} ${percent[1]}%`}>
        <span className="team-0" style={{ width: `${share[0] * 100}%` }} />
        <span className="team-1" style={{ width: `${share[1] * 100}%` }} />
      </div>
    </div>
  );
}

function count(events: MatchEvent[], kind: MatchEvent["kind"], team: Team) {
  return events.filter((e) => e.kind === kind && e.team === team).length;
}

export function Events({ events, frames, fps }: { events: MatchEvent[]; frames: [number, number]; fps: number }) {
  const latest = events.slice(-FEED_LENGTH).reverse();
  return (
    <section className="events" aria-label="Match events">
      <Possession frames={frames} />
      <table>
        <thead>
          <tr><th /><th>{TEAM_NAME[0]}</th><th>{TEAM_NAME[1]}</th></tr>
        </thead>
        <tbody>
          <tr><th>Passes</th><td>{count(events, "pass", 0)}</td><td>{count(events, "pass", 1)}</td></tr>
          <tr><th>Lost to interceptions</th><td>{count(events, "interception", 0)}</td><td>{count(events, "interception", 1)}</td></tr>
        </tbody>
      </table>
      <ol className="feed" aria-live="polite">
        {latest.map((e) => (
          <li key={`${e.frame}-${e.from_id}-${e.to_id}`}>
            <span className="time">{clock(e.frame / fps)}</span>
            <span className={`dot team-${e.team}`} />
            {e.kind === "pass"
              ? `Pass, ${TEAM_NAME[e.team]}: #${e.from_id} to #${e.to_id}`
              : `Interception: #${e.to_id} takes it from #${e.from_id}`}
          </li>
        ))}
        {latest.length === 0 && <li className="muted">No passes yet.</li>}
      </ol>
    </section>
  );
}
