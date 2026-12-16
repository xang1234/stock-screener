import { METRICS, plural } from '../catalog/economicCatalogModel';
import { humanize } from '../research/researchModel';

const DAY_MS = 24 * 60 * 60 * 1000;
const MAX_DAYS = 366; // the history API's bound
const SHOWN_SYMBOLS = 5;
const EVIDENCE = [
  ['development_observation_ids', 'new development'],
  ['source_family_ids', 'new source family', 'new source families'],
  ['signal_ids', 'new signal'],
];

/**
 * Days of history back from now that still hold the publication last seen;
 * a spare day absorbs clock skew. Undefined leaves the API default.
 */
export function historyDays(lastSeenPublishedAt, now = Date.now()) {
  const seen = Date.parse(lastSeenPublishedAt ?? '');
  if (Number.isNaN(seen)) return undefined;
  return Math.min(MAX_DAYS, Math.max(1, Math.ceil((now - seen) / DAY_MS) + 1));
}

const observed = (generation, themeId) => (
  generation.observations?.find((row) => row.economic_theme_id === themeId) ?? null
);

function symbolList(rows) {
  const symbols = rows.map((row) => row.canonical_symbol ?? `security ${row.security_id}`);
  const more = symbols.length - SHOWN_SYMBOLS;
  return `${symbols.slice(0, SHOWN_SYMBOLS).join(', ')}${more > 0 ? ` +${more} more` : ''}`;
}

function memberChanges(before, after, market) {
  if (!Array.isArray(before.members) || !Array.isArray(after.members)) return [];
  const inMarket = (rows) => (market ? rows.filter((row) => row.market === market) : rows);
  const was = inMarket(before.members);
  const now = inMarket(after.members);
  const wasIds = new Set(was.map((row) => row.security_id));
  const nowIds = new Set(now.map((row) => row.security_id));
  const noun = market ? `${market} stock` : 'stock';
  return [
    ['Added', now.filter((row) => !wasIds.has(row.security_id))],
    ['Removed', was.filter((row) => !nowIds.has(row.security_id))],
  ]
    .filter(([, rows]) => rows.length)
    .map(([verb, rows]) => `${verb} ${plural(rows.length, noun)}: ${symbolList(rows)}`);
}

function evidenceChanges(before, after) {
  if (!before.source_refs || !after.source_refs) return [];
  return EVIDENCE.flatMap(([field, one, many]) => {
    const seen = new Set(before.source_refs[field] ?? []);
    const added = (after.source_refs[field] ?? []).filter((id) => !seen.has(id)).length;
    return added ? [plural(added, one, many)] : [];
  });
}

// A shift counts only between two ranks of one theme, under one ranking
// method, in ranked groups the publication verified.
function rankChanges(before, after, window, notes) {
  const [base, now] = [window[0], window[window.length - 1]];
  if (before.economic_theme_id !== after.economic_theme_id) {
    notes.push('Ranks are not compared across the merge.');
    return [];
  }
  if (window.some((generation) => generation.metrics_formula_version !== base.metrics_formula_version)) {
    notes.push('The ranking method changed since you last looked, so ranks are not compared.');
    return [];
  }
  let unverified = false;
  const changes = METRICS.flatMap(({ key, label }) => {
    const was = before.rankings?.[key];
    const is = after.rankings?.[key];
    if (was?.rank == null && is?.rank == null) return [];
    const wasCohort = base.ranking_cohorts?.[key];
    const isCohort = now.ranking_cohorts?.[key];
    if (was?.rank == null) {
      if (isCohort?.status !== 'known') {
        unverified = true;
        return [];
      }
      return [`Entered ${label} at #${is.rank} of ${isCohort.size}`];
    }
    if (is?.rank == null) {
      if (wasCohort?.status !== 'known') {
        unverified = true;
        return [];
      }
      return [`Left ${label} (was #${was.rank} of ${wasCohort.size})`];
    }
    if (wasCohort?.status !== 'known' || isCohort?.status !== 'known') {
      unverified = true;
      return [];
    }
    return was.rank === is.rank
      ? []
      : [`${label} rank #${was.rank} of ${wasCohort.size} → #${is.rank} of ${isCohort.size}`];
  });
  if (unverified) notes.push('Some ranked groups could not be verified, so their ranks are not compared.');
  return changes;
}

/**
 * What changed for a follow between the publication it last saw and
 * `currentGenerationId`, read from one history response. Only what both
 * captured publications can support is compared; the notes say what was not.
 */
export function describeChanges(history, follow, currentGenerationId) {
  const generations = history?.generations ?? [];
  const baseIndex = generations.findIndex((row) => row.generation_id === follow.lastSeenGenerationId);
  const nowIndex = generations.findIndex((row) => row.generation_id === currentGenerationId);
  if (nowIndex < 0) return { status: 'unavailable', reason: 'History has not recorded the current publication yet.' };
  if (baseIndex < 0 || baseIndex > nowIndex) {
    return { status: 'unavailable', reason: 'History does not reach back to the publication you last saw.' };
  }
  const window = generations.slice(baseIndex, nowIndex + 1);
  // Prefer the theme that supplied the retained baseline when both source and target existed then.
  const before = [follow.lastSeenThemeId, follow.themeId, ...follow.mergedFrom.map(({ themeId }) => themeId)]
    .filter(Boolean)
    .map((themeId) => observed(window[0], themeId))
    .find(Boolean);
  const after = observed(window[window.length - 1], follow.themeId);
  const changes = [];
  const notes = [];
  if (!after) changes.push('Not in the current publication');
  else if (!before) changes.push('Back in the publication after being absent');
  else {
    if (before.lifecycle !== after.lifecycle) {
      changes.push(`Lifecycle: ${humanize(before.lifecycle) ?? 'unknown'} → ${humanize(after.lifecycle) ?? 'unknown'}`);
    }
    changes.push(
      ...rankChanges(before, after, window, notes),
      ...memberChanges(before, after, follow.market),
      ...evidenceChanges(before, after),
    );
  }
  const since = Date.parse(window[0].published_at);
  if ((history.gaps ?? []).some((gap) => Date.parse(gap.end) > since)) {
    notes.push('Some publications since you last looked are missing from history.');
  }
  return { status: 'ok', changes, notes };
}
