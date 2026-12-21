import type { Frame, Hello, MatchEvent } from "./types";

const BORDER = 4;
// Standard pitch markings, in metres.
const CIRCLE_R = 9.15;
const BOX = { depth: 16.5, width: 40.32 };
const GOAL_BOX = { depth: 5.5, width: 18.32 };
const SPOT = 11;
const ARC_Y = Math.sqrt(CIRCLE_R ** 2 - (BOX.depth - SPOT) ** 2);
// Passes stay drawn for this long after they happen.
const ARROW_SECONDS = 4;
// Mown stripes across the pitch, as on a real one: decoration only.
const STRIPES = 12;

/** The markings at one end. `side` is -1 for left, 1 for right. */
function End({ side, half }: { side: -1 | 1; half: number }) {
  const box = ({ depth, width }: typeof BOX) => (
    <rect x={side < 0 ? -half : half - depth} y={-width / 2} width={depth} height={width} />
  );
  const arcX = side * (half - BOX.depth);
  return (
    <>
      {box(BOX)}
      {box(GOAL_BOX)}
      <circle cx={side * (half - SPOT)} cy={0} r={0.35} className="spot" />
      <path d={`M ${arcX} ${-ARC_Y} A ${CIRCLE_R} ${CIRCLE_R} 0 0 ${side < 0 ? 1 : 0} ${arcX} ${ARC_Y}`} />
    </>
  );
}

interface PitchProps {
  hello: Hello | null;
  frame: Frame | null;
  events: MatchEvent[];
  fps: number;
}

export function Pitch({ hello, frame, events, fps }: PitchProps) {
  const length = hello?.pitch_length_m ?? 105;
  const width = hello?.pitch_width_m ?? 68;
  const half = length / 2;
  const viewBox = [-half - BORDER, -width / 2 - BORDER, length + 2 * BORDER, width + 2 * BORDER];
  const recent = frame ? events.filter((e) => frame.frame - e.frame <= ARROW_SECONDS * fps).slice(-4) : [];
  return (
    <svg className="pitch" viewBox={viewBox.join(" ")} role="img" aria-label="Player positions">
      <g className="stripes" aria-hidden="true">
        {Array.from({ length: STRIPES }, (_, i) => (
          <rect
            key={i}
            className={i % 2 ? "mown" : undefined}
            x={-half + i * (length / STRIPES)}
            y={-width / 2}
            width={length / STRIPES}
            height={width}
          />
        ))}
      </g>
      <g className="lines">
        <rect x={-half} y={-width / 2} width={length} height={width} />
        <line x1={0} y1={-width / 2} x2={0} y2={width / 2} />
        <circle r={CIRCLE_R} />
        <circle r={0.35} className="spot" />
        <End side={-1} half={half} />
        <End side={1} half={half} />
      </g>
      <defs>
        <marker id="head" viewBox="0 0 6 6" refX="5" refY="3" markerWidth="4" markerHeight="4" orient="auto">
          <path d="M 0 0 L 6 3 L 0 6 z" />
        </marker>
      </defs>
      {recent.map((e) => (
        <line
          key={`${e.frame}-${e.from_id}-${e.to_id}`}
          className={`event ${e.kind} team-${e.team}`}
          x1={e.start.x}
          y1={e.start.y}
          x2={e.end.x}
          y2={e.end.y}
          markerEnd="url(#head)"
        />
      ))}
      {frame?.people.map((p) => (
        // Keying by ID lets CSS slide each dot from its old place to its new one.
        <g
          key={p.id}
          className={`person ${p.role} team-${p.team ?? "none"}`}
          style={{ transform: `translate(${p.x}px, ${p.y}px)` }}
        >
          <circle r={1.6} />
          <text y={0.55}>{p.id}</text>
        </g>
      ))}
      {frame?.ball && (
        <g className="ball" style={{ transform: `translate(${frame.ball.x}px, ${frame.ball.y}px)` }}>
          <circle className="halo" r={2} />
          <circle r={0.8} />
        </g>
      )}
    </svg>
  );
}
