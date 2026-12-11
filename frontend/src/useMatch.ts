import { useEffect, useState } from "react";
import { type Frame, type Hello, type Message, SCHEMA_VERSION, type Status } from "./types";

const RETRY_MS = 1500;

export interface Match {
  connected: boolean;
  outdated: boolean;
  hello: Hello | null;
  status: Status | null;
  frame: Frame | null;
}

const EMPTY: Match = { connected: false, outdated: false, hello: null, status: null, frame: null };

/** Live match state from the WebSocket. Reconnects by itself if the server restarts. */
export function useMatch(): Match {
  const [match, setMatch] = useState<Match>(EMPTY);

  useEffect(() => {
    let socket: WebSocket;
    let retry: number | undefined;
    let closed = false;

    const connect = () => {
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${scheme}://${location.host}/api/stream`);
      socket.onopen = () => setMatch((m) => ({ ...m, connected: true }));
      socket.onclose = () => {
        if (closed) return;
        setMatch((m) => ({ ...m, connected: false }));
        retry = window.setTimeout(connect, RETRY_MS);
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        const message = JSON.parse(event.data) as Message;
        setMatch((m) => {
          switch (message.type) {
            case "hello":
              return { ...m, hello: message, outdated: message.schema_version !== SCHEMA_VERSION };
            case "status":
              // A new or stopped run must not show the last run's players.
              return {
                ...m,
                status: message,
                frame: message.state === "finished" ? m.frame : null,
              };
            case "frame":
              return { ...m, frame: message };
          }
        });
      };
    };

    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      socket.close();
    };
  }, []);

  return match;
}
