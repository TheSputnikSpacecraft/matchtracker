import { useEffect, useRef, useState } from "react";
import { clock } from "./Events";
import { type MatchState, EMPTY_MATCH, replayUntil } from "./match";
import { Credit, MatchView } from "./MatchView";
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

  return (
    <main>
      <header>
        <h1>Match tracker: replay</h1>
        <span className="state" role="status">
          {failed ? "Could not load the replay" : replay ? `Match ${replay.match}` : "Loading…"}
        </span>
      </header>
      <p className="muted intro">
        A recording of the tracker's output on a 4-minute SoccerTrack clip. Press play: the pitch
        map, possession and passes follow the video. Positions come from our detector and tracker, not
        from labels.
      </p>
      <video ref={video} className="video" src={`${base}.mp4`} controls muted playsInline preload="auto" />
      <MatchView state={state} />
      <dl>
        <div>
          <dt>Match clip time</dt>
          <dd>{state.frame ? clock(state.frame.video_time_s) : "–"}</dd>
        </div>
        <div>
          <dt>People tracked</dt>
          <dd>{state.frame ? state.frame.people.length : "–"}</dd>
        </div>
      </dl>
      <Credit />
    </main>
  );
}
