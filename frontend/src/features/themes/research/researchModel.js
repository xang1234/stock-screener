import { formatPublishedAt, plural, presentRanking } from '../catalog/economicCatalogModel';

export const SECTIONS = [
  { key: 'overview', label: 'Overview' },
  { key: 'companies', label: 'Stocks' },
  { key: 'developments', label: 'Developments' },
  { key: 'evidence', label: 'Evidence' },
  { key: 'relationships', label: 'Related' },
];

const countOf = (value) => (Array.isArray(value) ? value.length : null);
const finiteOrNull = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null);

/** Tab counts from the payload; null when a list was not published, so zero stays a count. */
export const sectionCounts = (theme) => ({
  companies: countOf(theme.exposures),
  developments: countOf(theme.developments),
  evidence: finiteOrNull(theme.evidence?.source_family_count),
  relationships: countOf(theme.relationships),
});

export const isBoilerplateDefinition = (definition) => (
  !definition?.trim() || /^Economic exposure to /i.test(definition.trim())
);

const counted = (count, one, many = `${one}s`) => {
  if (count == null) return `${many} not published`;
  return count === 0 ? `no ${many} yet` : plural(count, one, many);
};

export function evidenceSentence(evidence) {
  const {
    source_family_count: sources,
    direct_observation_count: direct,
    derived_observation_count: derived,
    development_count: developments,
    signal_count: signals,
    latest_signal_at: latestAt,
  } = evidence ?? {};
  const latest = formatPublishedAt(latestAt);
  const observations = direct != null && derived != null ? `${direct} first-hand, ${derived} derived` : null;
  const built = sources == null
    ? ['Independent sources not published', observations && `${observations} observations`]
    : [`Built from ${plural(sources, 'independent source')}${observations ? `: ${observations}` : ''}`];
  return [
    ...built,
    counted(developments, 'development'),
    `${counted(signals, 'dated signal')}${latest ? `, latest ${latest}` : ''}`,
  ].filter(Boolean).join(' · ');
}

/**
 * One lens's percentile across a history read, oldest first. A point is null
 * where the theme was absent or unranked; gaps are holes in captured history,
 * not the window reaching back before history began.
 */
export function rankHistory(history, lensKey) {
  const generations = history?.generations ?? [];
  const captureGaps = (history?.gaps ?? []).filter((gap) => gap.reason !== 'history_unavailable');
  const gapStarts = captureGaps.map((gap) => parseTimestamp(gap.start)).filter((time) => time !== null);
  const points = [];
  const ranked = [];
  let prevTime = null;
  for (const generation of generations) {
    const curTime = parseTimestamp(generation.published_at);
    if (
      prevTime !== null
      && curTime !== null
      && gapStarts.some((time) => time >= prevTime && time <= curTime)
    ) {
      points.push(null);
    }
    const observations = generation.observations ?? [];
    const observation = observations.find((row) => row.economic_theme_id === history.canonical_economic_theme_id)
      ?? observations[0];
    const ranking = presentRanking(observation?.rankings?.[lensKey], generation.ranking_cohorts?.[lensKey]);
    if (ranking.ranked) {
      points.push(ranking.percentile);
      ranked.push({ percentile: ranking.percentile, rank: ranking.rank });
    } else {
      points.push(null);
    }
    prevTime = curTime;
  }
  let trend = null;
  if (ranked.length > 1) {
    const moved = ranked[0].rank - ranked.at(-1).rank;
    if (moved) trend = moved > 0 ? `up ${plural(moved, 'place')}` : `down ${plural(-moved, 'place')}`;
    else trend = ranked.every((point) => point.percentile === ranked[0].percentile) ? 'unchanged' : 'same rank';
  }
  return {
    points,
    publications: generations.length,
    since: generations[0]?.published_at ?? null,
    hasGaps: captureGaps.length > 0,
    trend,
  };
}

export const parseSection = (value) => (
  SECTIONS.some(({ key }) => key === value) ? value : 'overview'
);

export function themePath(themeId, generationId, section = 'overview') {
  const params = new URLSearchParams();
  if (generationId) params.set('generation', generationId);
  if (section !== 'overview') params.set('section', section);
  const query = params.toString();
  return `/themes/${encodeURIComponent(themeId)}${query ? `?${query}` : ''}`;
}

export function openedFrom({ pathname, search }, label, returnState) {
  return { from: `${pathname}${search}`, fromLabel: label, returnState };
}

export function backTarget(state) {
  return state?.from
    ? { to: state.from, label: state.fromLabel, state: state.returnState }
    : { to: '/themes', label: 'Economic Themes', state: undefined };
}

const parseTimestamp = (value) => {
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? null : parsed;
};

export function splitByDate(rows, field) {
  const dated = rows.filter((row) => row[field]);
  return {
    dated: dated.sort((left, right) => {
      const rightTime = parseTimestamp(right[field]);
      const leftTime = parseTimestamp(left[field]);
      if (rightTime !== null && leftTime !== null && rightTime !== leftTime) {
        return rightTime - leftTime;
      }
      return right[field].localeCompare(left[field]);
    }),
    undated: rows.filter((row) => !row[field]),
  };
}

export function safeHttpUrl(value) {
  try {
    const { protocol } = new URL(value);
    return protocol === 'http:' || protocol === 'https:' ? value : null;
  } catch {
    return null;
  }
}

export const formatStrength = (value) => (
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(2) : null
);

export const humanize = (code) => (
  code ? `${code.charAt(0).toUpperCase()}${code.slice(1)}`.replaceAll('_', ' ') : null
);

export function exposureLabel(exposure) {
  const strength = formatStrength(exposure.exposure_strength);
  return [
    humanize(exposure.exposure_kind) ?? 'Unclassified',
    strength === null ? 'strength not rated' : `strength ${strength}`,
    humanize(exposure.directness),
  ].filter(Boolean).join(' · ');
}
