import { SCREENER_OPTIONS } from '../../scan/constants';
import { companyKey } from './companyActionModel';
import { humanize } from './researchModel';

const REASONS = {
  not_in_scan: 'Not in this scan',
  no_completed_market_scan: 'No completed market scan',
  symbol_unavailable: 'Symbol unavailable',
  exposures_not_published: 'Companies not published',
  insufficient_breadth_coverage: 'Needs ≥5 stocks and ≥80% coverage',
  calendar_unavailable: 'Market calendar unavailable',
  scan_date_unavailable: 'Scan date unavailable',
  no_priced_members: 'No priced members',
  benchmark_data_unavailable: 'Benchmark data unavailable',
  zero_total_contribution: 'Every member returned 0.0%',
  no_scan_for_session: 'No scan dated to this session',
};

export const reasonText = (code) => REASONS[code] ?? humanize(code) ?? 'Unavailable';

const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const signed = (value, unit) => (finite(value) ? `${value > 0 ? '+' : ''}${value.toFixed(1)}${unit}` : null);

export const formatRating = (value) => (finite(value) ? String(Number(value.toFixed(1))) : null);
export const formatPercent = (value) => (finite(value) ? `${value.toFixed(1)}%` : null);
export const formatShare = (fraction) => (finite(fraction) ? formatPercent(fraction * 100) : null);
export const formatReturn = (value) => signed(value, '%');
export const formatSpread = (value) => signed(value, ' pp');

export function signColor(value) {
  if (value > 0) return 'success.main';
  return value < 0 ? 'error.main' : 'text.primary';
}

const plural = (count, one, many) => `${count} ${count === 1 ? one : many}`;

export function scanStatus(row) {
  if (row.status === 'matched' && typeof row.passes === 'boolean') {
    return { label: row.passes ? 'Pass' : 'Fail', reason: null };
  }
  return { label: 'Unknown', reason: row.status === 'matched' ? 'No template result' : reasonText(row.reason) };
}

export const stageText = (row) => row.stage_name ?? (finite(row.stage) ? `Stage ${row.stage}` : null);

export function setupText(setup) {
  if (!setup) return null;
  const score = finite(setup.score) ? `score ${setup.score.toFixed(1)}` : null;
  const ready = { true: 'Ready', false: 'Not ready' }[setup.ready];
  return [setup.pattern ?? 'No pattern', score, ready].filter(Boolean).join(' · ');
}

export function scanRowsByCompany(view, market) {
  return new Map(view?.market === market ? view.companies.map((row) => [companyKey(row), row]) : []);
}

export function scanFreshness(scan) {
  if (scan.is_stale === true) {
    return { severity: 'warning', label: `Stale: ${plural(scan.missed_sessions, 'missed session', 'missed sessions')}` };
  }
  if (scan.is_stale === false) return null;
  return { severity: 'info', label: `Freshness unknown: ${reasonText(scan.stale_reason).toLowerCase()}` };
}

const screenerLabel = (id) => SCREENER_OPTIONS.find((option) => option.id === id)?.label ?? humanize(id);

export function scanSummary(scan, coverage) {
  const { market_securities: total, matched_in_scan: matched, missing_from_scan: missing } = coverage;
  const unavailable = coverage.symbol_unavailable_in_market;
  return [
    `Scan of ${scan.as_of_date ?? 'an unknown date'}`,
    scan.screener_types?.map(screenerLabel).join(', '),
    finite(matched) && finite(total) && `${matched} of ${total} matched`,
    finite(missing) && `${missing} missing`,
    unavailable > 0 && `${unavailable} without a symbol`,
  ].filter(Boolean).join(' · ');
}

export const BREADTH_METRICS = [
  ['median_rs_rating', 'Median RS', formatRating],
  ['stage_2_pct', 'Stage 2', formatPercent],
  ['passes_template_pct', 'Passing template', formatPercent],
  ['above_sma50_pct', 'Above SMA50', formatPercent],
  ['above_sma200_pct', 'Above SMA200', formatPercent],
  ['within_10pct_of_52w_high_pct', 'Within 10% of 52w high', formatPercent],
];

export function breadthCell(metric, format) {
  const { valid_count: valid, eligible_count: eligible } = metric;
  return {
    value: format(metric.value) ?? reasonText(metric.reason),
    counts: finite(eligible) ? `${valid} of ${eligible} with data` : `${valid} with data`,
  };
}

export function horizonCells(horizon) {
  const { priced_count: priced, eligible_count: eligible, missing_count: missing } = horizon;
  return [
    horizon.start_date && horizon.end_date
      ? `${horizon.start_date} to ${horizon.end_date}`
      : reasonText(horizon.benchmark_reason ?? horizon.reason),
    formatReturn(horizon.basket_return) ?? reasonText(horizon.reason),
    formatReturn(horizon.benchmark_return) ?? reasonText(horizon.benchmark_reason),
    formatSpread(horizon.relative_return) ?? reasonText(horizon.reason ?? horizon.benchmark_reason),
    formatShare(horizon.top_contributor_share) ?? reasonText(horizon.top_contributor_reason),
    finite(eligible) ? `${priced} of ${eligible}${missing > 0 ? ` (${missing} missing)` : ''}` : `${priced} priced`,
  ];
}

export function confirmationSummary(view) {
  const { market_securities: total, matched_in_scan: matched } = view.coverage;
  const ratio = formatShare(view.coverage.coverage_ratio);
  return [
    `As of ${view.as_of_date ?? 'an unknown date'}`,
    `Benchmark ${view.benchmark_symbol}`,
    view.price_convention === 'adj_close' ? 'Adjusted closes' : humanize(view.price_convention),
    finite(matched) && finite(total)
      ? `${matched} of ${total} in the scan${ratio ? ` (${ratio})` : ''}`
      : reasonText(view.coverage.reason ?? view.scan_reason),
  ].join(' · ');
}

/** Rule-based: 21- and 63-session returns relative to the benchmark both above or both below zero. */
export function priceVerdict(view) {
  const rel21 = view?.horizons?.[21]?.relative_return;
  const rel63 = view?.horizons?.[63]?.relative_return;
  if (!finite(rel21) || !finite(rel63)) return null;
  const benchmark = view.benchmark_symbol;
  if (rel21 > 0 && rel63 > 0) {
    return { label: 'Price agrees', color: 'success', rule: `Basket leads ${benchmark} over both 21 and 63 sessions.` };
  }
  if (rel21 < 0 && rel63 < 0) {
    return { label: 'Price disagrees', color: 'error', rule: `Basket trails ${benchmark} over both 21 and 63 sessions.` };
  }
  return { label: 'Mixed', color: 'warning', rule: `Basket is not ahead of or behind ${benchmark} over both 21 and 63 sessions.` };
}

export function basketCaveat(view, symbol) {
  const horizon = view?.horizons?.[21];
  if (horizon?.eligible_count === 1) {
    return `Single-stock basket: these are ${symbol ? `${symbol}’s` : 'one stock’s'} own returns, not a theme-wide move.`;
  }
  const share = horizon?.top_contributor_share;
  return finite(share) && share >= 0.5
    ? `One stock accounts for ${Math.round(share * 100)}% of absolute 21-session stock-return contributions.`
    : null;
}

/** One line when every breadth measure is blocked for the same reason; null when tiles should show. */
export function breadthSummary(view) {
  const metrics = BREADTH_METRICS.map(([key]) => view?.breadth?.[key]);
  if (metrics.some((metric) => !metric || finite(metric.value))) return null;
  const reasons = new Set(metrics.map((metric) => metric.reason));
  if (reasons.size !== 1) return null;
  const [reason] = reasons;
  if (reason !== 'insufficient_breadth_coverage') return `Breadth: ${reasonText(reason).toLowerCase()}.`;
  const members = metrics[0].eligible_count ?? view.coverage?.market_securities;
  return 'Breadth needs at least 5 priced stocks with 80% coverage'
    + `${finite(members) ? `; this theme has ${plural(members, `${view.market} stock`, `${view.market} stocks`)}` : ''}.`;
}
