import {
  Box,
  Link,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { formatShortDate, plural, rankingReasonText } from '../catalog/economicCatalogModel';
import { formatSpread, reasonText } from '../research/marketContextModel';
import {
  ROTATION_CHANNELS,
  TRAIL_FIELDS,
  WINDOWS,
  formatPoints,
  rotationReasonText,
  splitTrail,
} from './rotationModel';

const GLYPH = { rising: '▲', falling: '▼' };
const top = { verticalAlign: 'top' };

/** "7d ▲ +12 rising", "7d +4", or "7d —" with the theme's own reason when the window has none. */
function changeText(record, window, windowReason) {
  if (record.change === null) {
    return record.reason && record.reason !== windowReason
      ? `${window} — ${rotationReasonText(record.reason)}`
      : `${window} —`;
  }
  const glyph = GLYPH[record.direction];
  const value = formatPoints(record.change, true);
  return glyph ? `${window} ${glyph} ${value} ${record.direction}` : `${window} ${value}`;
}

function rankText(channel, rankChange) {
  const tie = channel.tiedCount > 1 ? ` tie ×${channel.tiedCount}` : '';
  let move = '';
  if (rankChange > 0) move = ` ▲${rankChange}`;
  else if (rankChange < 0) move = ` ▼${-rankChange}`;
  else if (rankChange === 0) move = ' =';
  return `#${channel.rank}${tie}${move}`;
}

/** A channel's percentile over the trail, x by publication time, split at history breaks. */
function Sparkline({ trail, field }) {
  const runs = splitTrail(trail, (point) => (
    Number.isFinite(point[field]) ? { value: point[field], time: Date.parse(point.published_at) } : null
  ));
  if (runs.length === 0) return null;
  const times = runs.flat().map((point) => point.time);
  const start = Math.min(...times);
  const end = Math.max(...times);
  const x = (time) => (end > start ? ((time - start) / (end - start)) * 100 : 50);
  return (
    <Box
      component="svg"
      viewBox="0 0 100 24"
      preserveAspectRatio="none"
      aria-hidden
      sx={{ display: 'block', width: 96, height: 20, mt: 0.5, color: 'text.secondary' }}
    >
      {runs.map((run) => (
        <polyline
          key={run[0].at}
          points={(run.length === 1 ? [run[0], run[0]] : run).map((p) => `${x(p.time)},${22 - (p.value / 100) * 20}`).join(' ')}
          fill="none"
          stroke="currentColor"
          strokeWidth={run.length === 1 ? 3 : 1.5}
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </Box>
  );
}

function ChannelCell({ channel, row, field, windows, showRank }) {
  return (
    <TableCell sx={{ ...top, minWidth: 136 }}>
      <Typography variant="body2" fontWeight={700}>
        {channel.percentile === null ? '—' : `${formatPoints(channel.percentile)} ${channel.level}`}
      </Typography>
      {channel.percentile === null && (
        <Typography variant="caption" display="block" color="text.secondary">
          {rankingReasonText(channel.reason ?? 'not_published')}
        </Typography>
      )}
      {showRank && channel.rank !== null && (
        <Typography variant="caption" display="block">{rankText(channel, row.narrativeRankChange)}</Typography>
      )}
      {WINDOWS.map(({ key }) => (
        <Typography key={key} variant="caption" display="block" color="text.secondary">
          {changeText(channel.changes[key], key, windows?.[key]?.reason)}
        </Typography>
      ))}
      <Sparkline trail={row.trail} field={field} />
    </TableCell>
  );
}

function StrengthCell({ strength, lastSession }) {
  if (strength.asOf === null) {
    return (
      <TableCell sx={top}>
        <Typography variant="body2">—</Typography>
        <Typography variant="caption" color="text.secondary">
          {rotationReasonText(strength.reason ?? 'basket_unavailable')}
        </Typography>
      </TableCell>
    );
  }
  const stale = lastSession && strength.asOf < lastSession ? ' · stale' : '';
  return (
    <TableCell sx={{ ...top, minWidth: 128 }}>
      {[['21d', strength.rel21, strength.rel21Reason], ['63d', strength.rel63, strength.rel63Reason]].map(
        ([label, value, reason]) => (
          <Typography key={label} variant="body2">
            {value === null ? `${label} — ${reasonText(reason ?? 'not_computed')}` : `${label} ${formatSpread(value)}`}
          </Typography>
        ),
      )}
      <Typography variant="caption" color="text.secondary">
        {`vs ${strength.benchmark ?? 'benchmark'} · as of ${formatShortDate(strength.asOf)}${stale}`}
      </Typography>
    </TableCell>
  );
}

/** Every theme with each channel's level, 7d and 28d changes and trail; focus or click selects a row. */
export default function RotationTable({ rows, selectedId, onSelect, onOpen, windows, market, lastSession }) {
  return (
    <TableContainer component={Paper} variant="outlined">
      <Table size="small" aria-label="Theme rotation">
        <TableHead>
          <TableRow>
            <TableCell>Theme</TableCell>
            {ROTATION_CHANNELS.map(({ key, label }) => <TableCell key={key}>{label}</TableCell>)}
            <TableCell>Market strength</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {rows.map((row) => {
            const current = row.id === selectedId;
            return (
              <TableRow
                key={row.id}
                hover
                selected={current}
                aria-current={current || undefined}
                onClick={() => onSelect(row.id)}
                onFocus={() => onSelect(row.id)}
              >
                <TableCell component="th" scope="row" sx={{ ...top, minWidth: 180 }}>
                  <Link
                    component="button"
                    type="button"
                    variant="body2"
                    fontWeight={700}
                    textAlign="left"
                    onClick={() => onOpen(row)}
                  >
                    {row.name}
                  </Link>
                  <Typography variant="caption" display="block" color="text.secondary">
                    {plural(row.members, 'stock')}
                    {row.marketMembers !== null && ` · ${row.marketMembers} in ${market}`}
                  </Typography>
                  {row.labels.map((label) => (
                    <Typography key={label} variant="caption" display="block">{label}</Typography>
                  ))}
                </TableCell>
                {ROTATION_CHANNELS.map(({ key }) => (
                  <ChannelCell
                    key={key}
                    channel={row.channels[key]}
                    row={row}
                    field={TRAIL_FIELDS[key]}
                    windows={windows}
                    showRank={key === 'narrative_attention'}
                  />
                ))}
                <StrengthCell strength={row.strength} lastSession={lastSession} />
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </TableContainer>
  );
}
