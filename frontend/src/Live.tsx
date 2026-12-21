import { useState } from "react";
import { clock } from "./Events";
import { Credit, MatchView } from "./MatchView";
import { useMatch } from "./useMatch";

const MATCH = "117093";
// Frames are held back this long so missed balls can be filled in (configs/default.yaml).
const BALL_DELAY_S = 0.96;

/** The live demo: starts the pipeline on the server and shows its stream. */
export function Live() {
  const match = useMatch();
  const { connected, outdated, status, frame } = match;
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const running = status?.state === "running";

  const toggle = async () => {
    setBusy(true);
    setError(null);
    try {
      const response = running
        ? await fetch("/api/session", { method: "DELETE" })
        : await fetch("/api/session", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ match: MATCH }),
          });
      if (!response.ok) {
        const body = await response.json().catch(() => null);
        setError(typeof body?.detail === "string" ? body.detail : "The server refused the request.");
      }
    } catch {
      setError("Could not reach the server.");
    } finally {
      setBusy(false);
    }
  };

  const state = !connected
    ? "Connecting to the server…"
    : running && !frame
      ? "Loading the model…"
      : { idle: "Ready", running: "Running", finished: "Finished", failed: "Failed" }[
          status?.state ?? "idle"
        ];
  const problem = outdated
    ? "This page and the server are different versions. Reload the page."
    : (error ??
      (status?.state === "failed" ? `The run failed (${status.error}). See the server log.` : null));

  return (
    <main>
      <header>
        <h1>Match tracker</h1>
        <span className={running ? "state live" : "state"} role="status">
          {state}
        </span>
        <button onClick={toggle} disabled={!connected || busy}>
          {running ? "Stop" : "Start"}
        </button>
      </header>
      {problem && (
        <p className="problem" role="alert">
          {problem}
        </p>
      )}
      <div className="video">
        {running ? <img src="/api/video" alt="Match video with tracked people outlined" /> : "Press Start"}
      </div>
      <MatchView state={match} />
      <dl>
        <div>
          <dt>Match clip time</dt>
          <dd>{frame ? clock(frame.video_time_s) : "–"}</dd>
        </div>
        <div>
          <dt>People tracked</dt>
          <dd>{frame ? frame.people.length : "–"}</dd>
        </div>
        <div>
          <dt>Delay behind the video</dt>
          <dd>{frame?.latency_ms !== undefined ? `${(frame.latency_ms / 1000 + BALL_DELAY_S).toFixed(1)} s` : "–"}</dd>
        </div>
        <div>
          <dt>Frames dropped to keep up</dt>
          <dd>{frame?.dropped_frames ?? "–"}</dd>
        </div>
      </dl>
      <Credit />
    </main>
  );
}
