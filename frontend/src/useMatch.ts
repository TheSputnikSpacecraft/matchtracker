import { useEffect, useState } from "react";
import { apply, EMPTY_MATCH, type MatchState } from "./match";
import type { Message } from "./types";

const RETRY_MS = 1500;

export interface LiveMatch extends MatchState {
  connected: boolean;
}

/** Live match state from the WebSocket. Reconnects by itself if the server restarts. */
export function useMatch(): LiveMatch {
  const [connected, setConnected] = useState(false);
  const [match, setMatch] = useState<MatchState>(EMPTY_MATCH);

  useEffect(() => {
    let socket: WebSocket;
    let retry: number | undefined;
    let closed = false;

    const connect = () => {
      const scheme = location.protocol === "https:" ? "wss" : "ws";
      socket = new WebSocket(`${scheme}://${location.host}/api/stream`);
      socket.onopen = () => setConnected(true);
      socket.onclose = () => {
        if (closed) return;
        setConnected(false);
        retry = window.setTimeout(connect, RETRY_MS);
      };
      socket.onmessage = (event: MessageEvent<string>) => {
        const message = JSON.parse(event.data) as Message;
        setMatch((m) => apply(m, message));
      };
    };

    connect();
    return () => {
      closed = true;
      clearTimeout(retry);
      socket.close();
    };
  }, []);

  return { ...match, connected };
}
