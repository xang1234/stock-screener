import { lensOf, rankingReasonText } from '../catalog/economicCatalogModel';

// Roadmap thresholds: high at or above the 75th percentile, low below the
// 50th, rising or falling at a move of 10 percentile points.
export const HIGH = 75;
export const LOW = 50;
export const MOVE = 10;
export const WINDOWS = [{ key: '7d', label: '7d' }, { key: '28d', label: '28d' }];
export const ROTATION_CHANNELS = ['fundamental_attention', 'technical_attention', 'narrative_attention'].map(lensOf);
export const TRAIL_FIELDS = {
  fundamental_attention: 'fundamental_percentile',
  technical_attention: 'technical_percentile',
  narrative_attention: 'narrative_percentile',
};
export const Y_AXES = [
  { key: 'technical', label: 'Technicals percentile', market: false },
  { key: 'rel21', label: '21-day return vs benchmark (pp)', market: true },
  { key: 'rel63', label: '63-day return vs benchmark (pp)', market: true },
];

const REASONS = {
  gap_in_history: 'a publication in between was not recorded',
  methodology_changed: 'the scoring method changed in between',
  baseline_unavailable: 'no publication within 3 days of the comparison date',
  cohort_unverified: 'the ranked group could not be verified',
  channel_unavailable: 'not ranked at one end',
  theme_absent: 'the theme was missing from a publication',
  basket_unavailable: 'no basket computed yet',
  scan_after_cutoff: 'its scan finished after this publication',
  newer_publication_uncaptured: 'a newer publication is not recorded yet',
};
export const rotationReasonText = (code) => REASONS[code] ?? rankingReasonText(code);

const finite = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null);
const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const collator = new Intl.Collator(undefined, { sensitivity: 'base' });

export function levelOf(percentile) {
  if (finite(percentile) === null) return null;
  if (percentile >= HIGH) return 'high';
  return percentile < LOW ? 'low' : 'mid';
}

export function directionOf(change) {
  if (finite(change) === null) return null;
  if (change >= MOVE) return 'rising';
  return change <= -MOVE ? 'falling' : 'steady';
}

/** One decimal, truncated toward zero, so a shown 74.9 is never labelled high. */
export function formatPoints(value, signed = false) {
  if (finite(value) === null) return '—';
  const shown = Math.trunc(Number((value * 10).toFixed(6))) / 10 || 0;
  if (!signed || shown === 0) return String(shown);
  return `${shown > 0 ? '+' : '−'}${Math.abs(shown)}`;
}

/** Runs of consecutive points ``read`` can place, split at history breaks. */
export function splitTrail(trail, read) {
  const runs = [];
  let open = null;
  for (const point of trail ?? []) {
    const coords = read(point);
    if (!coords) {
      open = null;
    } else {
      if (!open || point.break_before) {
        open = [];
        runs.push(open);
      }
      open.push({ at: point.published_at, ...coords });
    }
  }
  return runs;
}

export const trailSegments = (trail) => splitTrail(trail, (point) => {
  const x = finite(point.fundamental_percentile);
  const y = finite(point.technical_percentile);
  return x === null || y === null ? null : { x, y };
});

function toChannel(channel) {
  return {
    percentile: finite(channel?.percentile),
    level: levelOf(channel?.percentile),
    rank: finite(channel?.rank),
    tiedCount: finite(channel?.tied_count),
    reason: channel?.reason ?? null,
    changes: Object.fromEntries(WINDOWS.map(({ key }) => {
      const record = channel?.changes?.[key] ?? {};
      const change = finite(record.percentile_change);
      return [key, {
        change,
        direction: directionOf(change),
        rankChange: finite(record.rank_change),
        baseline: finite(record.baseline_percentile),
        reason: record.reason ?? (change === null ? 'channel_unavailable' : null),
      }];
    })),
  };
}

/** Every "<high/rising> a, <low/falling> b" pair: neutral descriptions, never advice. */
function labelsOf(channels) {
  const named = ROTATION_CHANNELS.map(({ key, label }) => ({ name: label.toLowerCase(), ...channels[key] }));
  const pairs = (state, [first, second]) => named
    .filter((a) => state(a) === first)
    .flatMap((a) => named.filter((b) => state(b) === second).map((b) => `${capitalize(first)} ${a.name}, ${second} ${b.name}`));
  return [
    ...pairs((channel) => channel.level, ['high', 'low']),
    ...pairs((channel) => channel.changes['7d'].direction, ['rising', 'falling']),
  ];
}

function moveOf(rankChange) {
  if (rankChange === null) return 'unknown';
  if (rankChange === 0) return 'flat';
  return rankChange > 0 ? 'up' : 'down';
}

function toRow(theme) {
  const channels = Object.fromEntries(ROTATION_CHANNELS.map(({ key }) => [key, toChannel(theme.channels?.[key])]));
  const strength = theme.market_strength ?? {};
  const narrativeRankChange = channels.narrative_attention.changes['7d'].rankChange;
  return {
    id: theme.economic_theme_id,
    name: theme.display_name || 'Unnamed theme',
    members: finite(theme.member_count) ?? 0,
    marketMembers: finite(theme.market_member_count),
    channels,
    labels: labelsOf(channels),
    narrativeRankChange,
    narrativeMove: moveOf(narrativeRankChange),
    trail: theme.trail ?? [],
    strength: {
      rel21: finite(strength.rel_return_21d),
      rel21Reason: strength.rel_return_21d_reason ?? null,
      rel63: finite(strength.rel_return_63d),
      rel63Reason: strength.rel_return_63d_reason ?? null,
      medianRs: finite(strength.median_rs),
      asOf: strength.as_of_date ?? null,
      benchmark: strength.benchmark_symbol ?? null,
      reason: strength.reason ?? null,
    },
  };
}

const newsPercentile = (row) => row.channels.narrative_attention.percentile ?? -1;

function countsOf(rows) {
  const tally = new Map();
  for (const label of rows.flatMap((row) => row.labels)) tally.set(label, (tally.get(label) ?? 0) + 1);
  const moving = (key, direction) => rows.filter((row) => row.channels[key].changes['7d'].direction === direction).length;
  return {
    shown: rows.length,
    split: rows.filter((row) => row.labels.length > 0).length,
    labels: [...tally]
      .map(([label, count]) => ({ label, count }))
      .sort((a, b) => b.count - a.count || collator.compare(a.label, b.label)),
    moves: Object.fromEntries(ROTATION_CHANNELS.map(({ key }) => [
      key,
      { rising: moving(key, 'rising'), falling: moving(key, 'falling') },
    ])),
  };
}

/**
 * Rotation rows for the themes the overview's filters kept (``catalogRows``),
 * placed at fundamentals percentile (x) against ``axisKey`` (y). Market
 * strength axes read only the cached basket, never an evidence percentile.
 */
export function buildRotationView(rotation, catalogRows, axisKey) {
  const axis = Y_AXES.find((option) => option.key === axisKey) ?? Y_AXES[0];
  const kept = new Set(catalogRows.map((row) => row.id));
  const rows = (rotation?.themes ?? [])
    .filter((theme) => kept.has(theme.economic_theme_id))
    .map(toRow)
    .sort((a, b) => (
      (b.labels.length > 0) - (a.labels.length > 0)
      || newsPercentile(b) - newsPercentile(a)
      || collator.compare(a.name, b.name)
      || (a.id < b.id ? -1 : 1)
    ))
    .map((row) => ({
      ...row,
      x: row.channels.fundamental_attention.percentile,
      y: axis.market ? row.strength[axis.key] : row.channels.technical_attention.percentile,
    }));
  const placed = (row) => row.x !== null && row.y !== null;
  return {
    axis,
    rows,
    plotted: rows.filter(placed),
    unplotted: rows.filter((row) => !placed(row)),
    counts: countsOf(rows),
  };
}
