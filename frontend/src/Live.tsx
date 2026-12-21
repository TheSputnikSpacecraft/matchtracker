import { useState } from "react";
import { clock } from "./Events";
import { Credit, MatchView, Stat } from "./MatchView";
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
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true" />
          <div>
            <h1>Match tracker</h1>
            <p className="small muted">Live: detection, tracking, teams and passes as the video plays</p>
          </div>
        </div>
        <span className={running ? "pill live" : "pill"} role="status">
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
      <MatchView
        state={match}
        video={
          <div className="video">
            {running ? (
              <img src="/api/video" alt="Match video with tracked people outlined" />
            ) : (
              <span className="muted">Press Start to run the tracker on match {MATCH}</span>
            )}
          </div>
        }
        stats={
          <>
            <Stat label="Clip time" value={frame ? clock(frame.video_time_s) : "–"} />
            <Stat label="People tracked" value={frame ? frame.people.length : "–"} />
            <Stat
              label="Delay behind the video"
              value={
                frame?.latency_ms !== undefined
                  ? `${(frame.latency_ms / 1000 + BALL_DELAY_S).toFixed(1)} s`
                  : "–"
              }
            />
            <Stat label="Frames dropped to keep up" value={frame?.dropped_frames ?? "–"} />
          </>
        }
      />
      <Credit />
    </main>
  );
}
