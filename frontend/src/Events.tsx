import { possessionShare } from "./match";
import type { MatchEvent, Team } from "./types";

export const TEAM_NAME = ["Team A", "Team B"] as const;
const FEED_LENGTH = 10;

export const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;

function count(events: MatchEvent[], kind: MatchEvent["kind"], team: Team) {
  return events.filter((e) => e.kind === kind && e.team === team).length;
}

/** Passes per team, possession, and interceptions: the match at a glance. */
export function Scoreboard({ events, frames }: { events: MatchEvent[]; frames: [number, number] }) {
  const share = possessionShare(frames);
  const percent = share?.map((s) => Math.round(s * 100));
  return (
    <section className="card scoreboard" aria-label="Match summary">
      <div className="teams">
        {([0, 1] as const).map((team) => (
          <div key={team} className={`team side-${team}`}>
            <span className="team-name">
              <span className={`chip team-${team}`} aria-hidden="true" />
              {TEAM_NAME[team]}
            </span>
            <span className="big">{count(events, "pass", team)}</span>
            <span className="small muted">passes</span>
          </div>
        ))}
      </div>
      <div className="possession">
        <div className="labels">
          <span>{percent ? `${percent[0]}%` : "–"}</span>
          <span className="muted">Possession</span>
          <span>{percent ? `${percent[1]}%` : "–"}</span>
        </div>
        {share && percent ? (
          <div
            className="bar"
            role="img"
            aria-label={`Possession: ${TEAM_NAME[0]} ${percent[0]}%, ${TEAM_NAME[1]} ${percent[1]}%`}
          >
            <span className="team-0" style={{ flexGrow: share[0] }} />
            <span className="team-1" style={{ flexGrow: share[1] }} />
          </div>
        ) : (
          <div className="bar empty" aria-label="Nobody has had the ball yet" role="img" />
        )}
      </div>
      <table className="small">
        <tbody>
          <tr>
            <td>{count(events, "interception", 0)}</td>
            <th scope="row">Balls lost to interceptions</th>
            <td>{count(events, "interception", 1)}</td>
          </tr>
        </tbody>
      </table>
    </section>
  );
}

/** The latest passes and interceptions, newest first. */
export function Feed({ events, fps }: { events: MatchEvent[]; fps: number }) {
  const latest = events.slice(-FEED_LENGTH).reverse();
  return (
    <section className="card" aria-label="Latest events">
      <h2>Latest events</h2>
      <ol className="feed" aria-live="polite">
        {latest.map((e) => (
          <li key={`${e.frame}-${e.from_id}-${e.to_id}`}>
            <span className="time">{clock(e.frame / fps)}</span>
            <span className={`chip team-${e.team}`} aria-hidden="true" />
            <span className="what">
              {e.kind === "pass" ? (
                <>
                  <span className="kind">Pass</span> #{e.from_id} → #{e.to_id}
                </>
              ) : (
                <>
                  <span className="kind interception">Interception</span> #{e.to_id} wins it from #
                  {e.from_id}
                </>
              )}
            </span>
            <span className="small muted">{TEAM_NAME[e.team]}</span>
          </li>
        ))}
        {latest.length === 0 && <li className="muted">No passes yet.</li>}
      </ol>
    </section>
  );
}
