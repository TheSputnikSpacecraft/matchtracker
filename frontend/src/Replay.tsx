import { useEffect, useRef, useState } from "react";
import { clock } from "./Events";
import { type MatchState, EMPTY_MATCH, replayUntil } from "./match";
import { Credit, MatchView, Stat } from "./MatchView";
import type { Frame, Hello } from "./types";

export interface ReplayFile {
  match: string;
  hello: Hello;
  frames: Frame[];
}

/** A recorded run, played in step with its video. The video's position is the clock. */
export function Replay({ match }: { match: string }) {
  const base = `${import.meta.env.BASE_URL}replay/${match}`;
  const [replay, setReplay] = useState<ReplayFile | null>(null);
  const [failed, setFailed] = useState(false);
  const [state, setState] = useState<MatchState>(EMPTY_MATCH);
  const video = useRef<HTMLVideoElement>(null);

  useEffect(() => {
    fetch(`${base}.json`)
      .then((response) => (response.ok ? response.json() : Promise.reject(new Error(response.statusText))))
      .then((data: ReplayFile) => setReplay(data))
      .catch(() => setFailed(true));
  }, [base]);

  useEffect(() => {
    if (!replay) return;
    let shown = -1;
    let previous = EMPTY_MATCH;
    let request = 0;
    const tick = () => {
      const time = video.current?.currentTime ?? 0;
      const next = replayUntil(replay.hello, replay.frames, time, previous, shown);
      if (next.count !== shown) {
        shown = next.count;
        previous = next.state;
        setState(next.state);
      }
      request = requestAnimationFrame(tick);
    };
    tick();
    return () => cancelAnimationFrame(request);
  }, [replay]);

  const status = failed ? "Could not load the replay" : replay ? `Match ${replay.match}` : "Loading…";
  return (
    <main>
      <header className="topbar">
        <div className="brand">
          <span className="logo" aria-hidden="true" />
          <div>
            <h1>Match tracker</h1>
            <p className="small muted">
              A recording of the tracker on a 4-minute SoccerTrack clip. Press play: the map, possession
              and passes follow the video.
            </p>
          </div>
        </div>
        <span className="pill" role="status">
          {status}
        </span>
      </header>
      <MatchView
        state={state}
        video={
          <video
            ref={video}
            className="video"
            src={`${base}.mp4`}
            controls
            muted
            playsInline
            preload="auto"
            onLoadedMetadata={(e) => {
              // A link ending in #t=95 opens the replay at 1:35, to point someone at a moment.
              const start = Number(new URLSearchParams(window.location.hash.slice(1)).get("t"));
              if (start > 0) e.currentTarget.currentTime = start;
            }}
          />
        }
        stats={
          <>
            <Stat label="Clip time" value={state.frame ? clock(state.frame.video_time_s) : "–"} />
            <Stat label="People tracked" value={state.frame ? state.frame.people.length : "–"} />
            <Stat label="Passes found" value={state.events.filter((e) => e.kind === "pass").length} />
            <Stat
              label="Interceptions found"
              value={state.events.filter((e) => e.kind === "interception").length}
            />
          </>
        }
      />
      <p className="small muted note">
        Positions, teams and passes come from our detector, tracker and rules, not from labels. How often
        they are right is measured in the project's README.
      </p>
      <Credit />
    </main>
  );
}
