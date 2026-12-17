import { themePath } from '../research/researchModel';

export const TYPE_LABELS = {
  adverse_evidence: 'Adverse evidence',
  material_fact: 'New fact',
  breadth_change: 'Breadth change',
  stage2_entry: 'Stage 2 entrant',
  profile_pass: 'Newly passing',
};

const SECTIONS = {
  adverse_evidence: 'evidence',
  material_fact: 'evidence',
  breadth_change: 'overview',
  stage2_entry: 'companies',
  profile_pass: 'companies',
};

const ADVERSE = {
  contradiction: 'Contradicts earlier evidence',
  status_denied: 'Reported as denied',
  status_cancelled: 'Reported as cancelled',
};

const SUPPRESSED = {
  strategy_changed: 'Saved-profile passes not compared: the scan strategy changed.',
  no_scan_for_session: 'No completed market scan for this session.',
  no_previous_session_scan: 'No scan of the previous session to compare against.',
  membership_unavailable: 'No captured theme membership for this scan.',
  member_scan_unavailable: 'Some theme members were absent from one of the compared scans, so their stock comparisons were skipped.',
};

const DEGRADED = {
  history_baseline_unavailable:
    'Earlier publication history is unavailable, so some new evidence changes could not be diffed.',
  history_gap:
    'Some publications in this window are missing from history, so affected evidence changes are omitted.',
  development_unavailable:
    'Some development records could not be resolved, so affected evidence items are omitted.',
};

const plural = (count, word) => `${count} ${word}${count === 1 ? '' : 's'}`;

export function formatSessionDate(value) {
  return new Date(`${value}T00:00:00Z`).toLocaleDateString('en-US', {
    timeZone: 'UTC', weekday: 'short', month: 'short', day: 'numeric',
  });
}

/** Each market to read once: a follow's own, or the catalog's for a follow saved without one. */
export function briefingMarkets(follows, catalogMarket) {
  return [...new Set(follows.map((follow) => follow.market ?? catalogMarket).filter(Boolean))].sort();
}

/**
 * The followed themes' items in each market's briefing, one group per market
 * session, newest first. A follow of a merged theme matches its target. A
 * session without followed items still shows when a suppression note explains
 * why comparisons were skipped for that session.
 */
export function followedSessions(briefings, follows, catalogMarket) {
  const groups = [];
  for (const briefing of briefings) {
    if (!briefing) continue;
    const canonical = new Map((briefing.redirects ?? []).map((row) => [row.source_theme_id, row.canonical_theme_id]));
    const wanted = new Set(follows
      .filter((follow) => (follow.market ?? catalogMarket) === briefing.market)
      .flatMap((follow) => [
        follow.themeId,
        follow.lastSeenThemeId,
        ...(follow.mergedFrom ?? []).map((row) => row.themeId),
      ])
      .filter(Boolean)
      .map((themeId) => canonical.get(themeId) ?? themeId));
    const windowHasNoScan = Boolean(briefing.market_data?.is_stale && !briefing.market_data?.scan_id);
    for (const session of briefing.sessions ?? []) {
      const items = (session.items ?? []).filter((row) => wanted.has(row.economic_theme_id));
      const notes = [...new Set(
        (session.suppressed ?? [])
          .filter((row) => !row.economic_theme_id || wanted.has(row.economic_theme_id))
          .map((row) => row.reason),
      )]
        .filter((reason) => !(windowHasNoScan && reason === 'no_scan_for_session'))
        .map((reason) => SUPPRESSED[reason])
        .filter(Boolean);
      if (!items.length && !notes.length) continue;
      groups.push({
        market: briefing.market,
        sessionDate: session.session_date,
        items,
        notes,
      });
    }
  }
  return groups.sort((a, b) => b.sessionDate.localeCompare(a.sessionDate) || a.market.localeCompare(b.market));
}

/** One plain sentence per change; a direction is never stated. */
export function itemText({ item_type: type, detail }) {
  switch (type) {
    case 'material_fact':
      return detail.summary || 'New development';
    case 'adverse_evidence':
      return detail.summary || ADVERSE[detail.adverse_reason] || 'Adverse evidence';
    case 'breadth_change':
      return `Members above their 50-day average: ${detail.value > 0 ? '+' : ''}${detail.value} points over ${
        plural(detail.sessions, 'session')} (${detail.valid_count} of ${detail.eligible_count} measured; ${
        detail.added_count} added, ${detail.removed_count} removed)`;
    case 'stage2_entry':
      return `${detail.canonical_symbol} entered Stage 2 (was Stage ${detail.previous_stage})`;
    case 'profile_pass':
      return `${detail.canonical_symbol} newly passes the saved profile`;
    default:
      return TYPE_LABELS[type] ?? type;
  }
}

export const adverseReason = (detail) => ADVERSE[detail?.adverse_reason] ?? null;

/** The pinned publication's section, under the theme ID it was published with. */
export const itemPath = (item) => themePath(item.published_economic_theme_id, item.generation_id, SECTIONS[item.item_type]);

/** Navigation state carrying the item's market to the detail page's company/market selector. */
export const itemLinkState = (item) => (
  item.market
    ? { companyAction: { themeId: item.published_economic_theme_id, scope: 'all', market: item.market, selected: [] } }
    : undefined
);

export function staleNote({ market, days, market_data: data }) {
  if (!data?.is_stale) return null;
  if (!data.scan_id) {
    return `${market} has no completed market scan in the last ${plural(days, 'session')}, so stock changes are missing.`;
  }
  return `${market} market data is stale: the latest scan is from ${formatSessionDate(data.scan_as_of_date)}, ${
    plural(data.missed_sessions, 'session')} behind.`;
}

export function degradedNotes(briefing) {
  return (briefing?.degraded_reasons ?? [])
    .filter(Boolean)
    .map((reason) => DEGRADED[reason] ?? `Briefing is incomplete (${reason}).`);
}
