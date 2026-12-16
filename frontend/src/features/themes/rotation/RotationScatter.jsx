import { useId } from 'react';
import { Box } from '@mui/material';
import { useTheme } from '@mui/material/styles';
import { formatShortDate, plural } from '../catalog/economicCatalogModel';
import { HIGH, LOW, formatPoints, trailSegments } from './rotationModel';

const W = 480;
const H = 320;
const PAD = { left: 40, right: 14, top: 14, bottom: 40 };
const PLOT_W = W - PAD.left - PAD.right;
const PLOT_H = H - PAD.top - PAD.bottom;
const MOVE_TEXT = {
  up: 'news flow rank up',
  down: 'news flow rank down',
  flat: 'news flow rank unchanged',
  unknown: 'news flow rank change unknown',
};

const radius = (members) => 4 + Math.min(12, Math.sqrt(members) * 1.5);
const sx = (value) => PAD.left + (value / 100) * PLOT_W;

function triangle(move, x, y, r) {
  const tip = move === 'up' ? -r : r;
  return `M${x},${y + tip}L${x + r},${y - tip * 0.8}L${x - r},${y - tip * 0.8}Z`;
}

function Trail({ row, sy, highlight, color }) {
  const segments = trailSegments(row.trail);
  const points = segments.flat();
  const ends = points.length > 1 ? [points[0], points.at(-1)] : points;
  return (
    <g data-trail={row.id} opacity={highlight ? 1 : 0.35}>
      {segments.map((segment) => (
        <polyline
          key={segment[0].at}
          points={(segment.length === 1 ? [segment[0], segment[0]] : segment).map((p) => `${sx(p.x)},${sy(p.y)}`).join(' ')}
          fill="none"
          stroke={color}
          strokeWidth={highlight ? 2 : 1}
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      ))}
      {highlight && points.map((p) => (
        <circle key={p.at} cx={sx(p.x)} cy={sy(p.y)} r={2.5} fill={color}>
          <title>{`${formatShortDate(p.at)}: fundamentals ${formatPoints(p.x)}, technicals ${formatPoints(p.y)}`}</title>
        </circle>
      ))}
      {highlight && ends.map((p) => (
        <text key={`date-${p.at}`} x={sx(p.x) + 5} y={sy(p.y) - 5} fill={color}>{formatShortDate(p.at)}</text>
      ))}
    </g>
  );
}

/**
 * Fundamentals percentile (x) against the chosen axis (y), one mark per theme.
 * Mouse selection only; the table below is the keyboard and screen reader path.
 */
export default function RotationScatter({ rows, axis, selectedId, onSelect, allTrails }) {
  const theme = useTheme();
  const titleId = useId();
  const span = axis.market ? Math.max(5, Math.ceil(Math.max(0, ...rows.map((row) => Math.abs(row.y))) / 5) * 5) : 100;
  const sy = axis.market
    ? (value) => PAD.top + ((span - value) / (2 * span)) * PLOT_H
    : (value) => PAD.top + ((100 - value) / 100) * PLOT_H;
  const fills = {
    up: theme.palette.primary.main,
    down: theme.palette.warning.main,
    flat: theme.palette.text.secondary,
    unknown: 'none',
  };
  const ticks = [0, LOW, HIGH, 100];
  const yTicks = axis.market ? [-span, 0, span] : ticks;
  const selected = rows.find((row) => row.id === selectedId);
  const trailed = axis.market ? [] : rows.filter((row) => allTrails || row === selected);
  // The selected mark draws last so nothing covers it.
  const ordered = selected ? [...rows.filter((row) => row !== selected), selected] : rows;
  const guide = { stroke: 'currentColor', strokeDasharray: '3 3', opacity: 0.5 };
  return (
    <Box
      component="svg"
      viewBox={`0 0 ${W} ${H}`}
      role="img"
      aria-labelledby={titleId}
      // Font size is in viewBox units, so a narrow screen needs more of them.
      sx={{ display: 'block', width: '100%', height: 'auto', maxWidth: 640, fontSize: { xs: 15, sm: 11 }, color: 'text.secondary' }}
    >
      <title id={titleId}>
        {`Fundamentals percentile against ${axis.label} for ${plural(rows.length, 'theme')}. The table below lists the same values.`}
      </title>
      <rect x={PAD.left} y={PAD.top} width={PLOT_W} height={PLOT_H} fill="none" stroke="currentColor" opacity={0.3} />
      {[LOW, HIGH].map((value) => (
        <line key={`x${value}`} x1={sx(value)} x2={sx(value)} y1={PAD.top} y2={PAD.top + PLOT_H} {...guide} />
      ))}
      {(axis.market ? [0] : [LOW, HIGH]).map((value) => (
        <line key={`y${value}`} x1={PAD.left} x2={PAD.left + PLOT_W} y1={sy(value)} y2={sy(value)} {...guide} />
      ))}
      {ticks.map((value) => (
        <text key={`tx${value}`} x={sx(value)} y={PAD.top + PLOT_H + 14} textAnchor="middle" fill="currentColor">{value}</text>
      ))}
      {yTicks.map((value) => (
        <text key={`ty${value}`} x={PAD.left - 6} y={sy(value) + 4} textAnchor="end" fill="currentColor">
          {axis.market ? formatPoints(value, true) : value}
        </text>
      ))}
      <text x={PAD.left + PLOT_W / 2} y={H - 6} textAnchor="middle" fill="currentColor">
        Fundamentals percentile (low &lt; 50, high ≥ 75)
      </text>
      <text transform={`translate(12 ${PAD.top + PLOT_H / 2}) rotate(-90)`} textAnchor="middle" fill="currentColor">
        {axis.label}
      </text>
      {trailed.map((row) => (
        <Trail
          key={row.id}
          row={row}
          sy={sy}
          highlight={row === selected}
          color={row === selected ? theme.palette.text.primary : theme.palette.text.secondary}
        />
      ))}
      {ordered.map((row) => {
        const x = sx(row.x);
        const y = sy(row.y);
        const r = radius(row.members);
        const fill = fills[row.narrativeMove];
        const shape = {
          fill,
          fillOpacity: 0.75,
          stroke: row === selected ? theme.palette.text.primary : theme.palette.text.secondary,
          strokeWidth: row === selected ? 2.5 : 1,
        };
        return (
          <g key={row.id} data-mark={row.id} onClick={() => onSelect(row.id)} style={{ cursor: 'pointer' }}>
            <title>
              {`${row.name}: fundamentals ${formatPoints(row.x)}, ${axis.label} ${formatPoints(row.y, axis.market)}, `
                + `${MOVE_TEXT[row.narrativeMove]}, ${plural(row.members, 'stock')}`}
            </title>
            {row.narrativeMove === 'up' || row.narrativeMove === 'down'
              ? <path d={triangle(row.narrativeMove, x, y, r)} {...shape} />
              : <circle cx={x} cy={y} r={r} {...shape} />}
          </g>
        );
      })}
    </Box>
  );
}
