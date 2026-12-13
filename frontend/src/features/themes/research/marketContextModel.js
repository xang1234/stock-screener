import { SCREENER_OPTIONS } from '../../scan/constants';
import { companyKey } from './companyActionModel';
import { humanize } from './researchModel';

// Reason codes from the theme companies and market confirmation reads.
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
};

export const reasonText = (code) => REASONS[code] ?? humanize(code) ?? 'Unavailable';

const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const signed = (value, unit) => (finite(value) ? `${value > 0 ? '+' : ''}${value.toFixed(1)}${unit}` : null);

export const formatRating = (value) => (finite(value) ? String(Number(value.toFixed(1))) : null);
export const formatPercent = (value) => (finite(value) ? `${value.toFixed(1)}%` : null);
export const formatShare = (fraction) => (finite(fraction) ? formatPercent(fraction * 100) : null);
export const formatReturn = (value) => signed(value, '%');
export const formatSpread = (value) => signed(value, ' pp');

const plural = (count, one, many) => `${count} ${count === 1 ? one : many}`;

/** Pass and Fail only on a known template result; anything else is Unknown, never Fail. */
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

/** A companies read's rows by company, empty unless the read is for this market. */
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

/** Window, basket, benchmark, relative, top contributor share and priced members, each with its reason when missing. */
export function horizonCells(horizon) {
  const { priced_count: priced, eligible_count: eligible, missing_count: missing } = horizon;
  return [
    horizon.start_date && horizon.end_date ? `${horizon.start_date} to ${horizon.end_date}` : reasonText(horizon.reason),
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
