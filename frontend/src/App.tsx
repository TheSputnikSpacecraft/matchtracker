import { useState } from "react";
import { Pitch } from "./Pitch";
import { useMatch } from "./useMatch";

const MATCH = "117093";

const clock = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${Math.floor(seconds % 60).toString().padStart(2, "0")}`;

export function App() {
  const { connected, outdated, hello, status, frame } = useMatch();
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
      <Pitch hello={hello} frame={frame} />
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
          <dt>Frames processed per second</dt>
          <dd>{frame ? (1000 / frame.times_ms.total).toFixed(1) : "–"}</dd>
        </div>
      </dl>
      <footer>
        Video: <a href="https://huggingface.co/datasets/atomscott/soccertrack-v2">SoccerTrack v2</a>,{" "}
        <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>, with boxes added.
      </footer>
    </main>
  );
}
