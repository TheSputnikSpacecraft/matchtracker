import type { Frame, Hello } from "./types";

const BORDER = 4;
// Standard pitch markings, in metres.
const CIRCLE_R = 9.15;
const BOX = { depth: 16.5, width: 40.32 };
const GOAL_BOX = { depth: 5.5, width: 18.32 };
const SPOT = 11;
const ARC_Y = Math.sqrt(CIRCLE_R ** 2 - (BOX.depth - SPOT) ** 2);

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

export function Pitch({ hello, frame }: { hello: Hello | null; frame: Frame | null }) {
  const length = hello?.pitch_length_m ?? 105;
  const width = hello?.pitch_width_m ?? 68;
  const half = length / 2;
  const viewBox = [-half - BORDER, -width / 2 - BORDER, length + 2 * BORDER, width + 2 * BORDER];
  return (
    <svg className="pitch" viewBox={viewBox.join(" ")} role="img" aria-label="Player positions">
      <g className="lines">
        <rect x={-half} y={-width / 2} width={length} height={width} />
        <line x1={0} y1={-width / 2} x2={0} y2={width / 2} />
        <circle r={CIRCLE_R} />
        <circle r={0.35} className="spot" />
        <End side={-1} half={half} />
        <End side={1} half={half} />
      </g>
      {frame?.people.map((p) => (
        // Keying by ID lets CSS slide each dot from its old place to its new one.
        <g key={p.id} className={`person ${p.role}`} style={{ transform: `translate(${p.x}px, ${p.y}px)` }}>
          <circle r={1.5} />
          <text y={0.55}>{p.id}</text>
        </g>
      ))}
      {frame?.ball && <circle className="ball" cx={frame.ball.x} cy={frame.ball.y} r={0.8} />}
    </svg>
  );
}
