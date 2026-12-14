import { describe, expect, it } from 'vitest';
import {
  basketCaveat,
  breadthCell,
  breadthSummary,
  confirmationSummary,
  formatPercent,
  formatRating,
  formatReturn,
  formatShare,
  formatSpread,
  horizonCells,
  priceVerdict,
  reasonText,
  scanFreshness,
  scanRowsByCompany,
  scanStatus,
  scanSummary,
  setupText,
  signColor,
  stageText,
} from './marketContextModel';

describe('market context formatting', () => {
  it('keeps zero as a value and null as missing', () => {
    expect([formatRating(0), formatRating(92), formatRating(81.5), formatRating(null)]).toEqual(['0', '92', '81.5', null]);
    expect([formatPercent(0), formatPercent(66.666), formatPercent(undefined)]).toEqual(['0.0%', '66.7%', null]);
    expect([formatReturn(0), formatReturn(3), formatReturn(-1.25), formatReturn(null)]).toEqual(['0.0%', '+3.0%', '-1.3%', null]);
    expect([formatSpread(0), formatSpread(2), formatSpread(-0.5), formatSpread(null)]).toEqual(['0.0 pp', '+2.0 pp', '-0.5 pp', null]);
    expect(formatRating(Number.NaN)).toBeNull();
  });

  it('reads a fraction as a percentage', () => {
    expect([formatShare(0.714), formatShare(0), formatShare(1), formatShare(null)]).toEqual(['71.4%', '0.0%', '100.0%', null]);
  });

  it.each([
    ['not_in_scan', 'Not in this scan'],
    ['no_completed_market_scan', 'No completed market scan'],
    ['symbol_unavailable', 'Symbol unavailable'],
    ['exposures_not_published', 'Companies not published'],
    ['insufficient_breadth_coverage', 'Needs ≥5 stocks and ≥80% coverage'],
    ['calendar_unavailable', 'Market calendar unavailable'],
    ['scan_date_unavailable', 'Scan date unavailable'],
    ['no_priced_members', 'No priced members'],
    ['benchmark_data_unavailable', 'Benchmark data unavailable'],
    ['zero_total_contribution', 'Every member returned 0.0%'],
    ['some_new_reason', 'Some new reason'],
    [null, 'Unavailable'],
  ])('explains %s', (code, text) => {
    expect(reasonText(code)).toBe(text);
  });
});

describe('a company row in the market scan', () => {
  const matched = (fields) => ({ status: 'matched', reason: null, passes: null, ...fields });

  it('passes or fails only on a known template result', () => {
    expect(scanStatus(matched({ passes: true }))).toEqual({ label: 'Pass', reason: null });
    expect(scanStatus(matched({ passes: false }))).toEqual({ label: 'Fail', reason: null });
    expect(scanStatus(matched({ passes: null }))).toEqual({ label: 'Unknown', reason: 'No template result' });
    expect(scanStatus({ status: 'unknown', reason: 'not_in_scan', passes: null }))
      .toEqual({ label: 'Unknown', reason: 'Not in this scan' });
    expect(scanStatus({ status: 'unknown', reason: 'no_completed_market_scan', passes: false }).label).toBe('Unknown');
  });

  it('names the stage and the setup, keeping a zero score', () => {
    expect(stageText({ stage: 2, stage_name: 'Stage 2' })).toBe('Stage 2');
    expect(stageText({ stage: 3, stage_name: null })).toBe('Stage 3');
    expect(stageText({ stage: null, stage_name: null })).toBeNull();
    expect(setupText({ pattern: 'VCP', score: 84, ready: true, pivot_price: 140 })).toBe('VCP · score 84.0 · Ready');
    expect(setupText({ pattern: null, score: 0, ready: false, pivot_price: null })).toBe('No pattern · score 0.0 · Not ready');
    expect(setupText({ pattern: 'Cup', score: null, ready: null, pivot_price: null })).toBe('Cup');
    expect(setupText(null)).toBeNull();
  });

  it('joins rows only from a read of the same market', () => {
    const row = { security_id: 7, exposures: [{ exposure_id: 'e1' }], status: 'matched' };
    const unresolved = { security_id: null, exposures: [{ exposure_id: 'e9' }], status: 'unknown' };
    const view = { market: 'HK', companies: [row, unresolved] };

    expect(scanRowsByCompany(view, 'HK')).toEqual(new Map([[7, row], ['exposure:e9', unresolved]]));
    expect(scanRowsByCompany(view, 'US').size).toBe(0);
    expect(scanRowsByCompany(undefined, 'US').size).toBe(0);
  });
});

describe('the scan behind a market read', () => {
  const scan = (fields) => ({
    as_of_date: '2026-12-11', screener_types: ['minervini', 'canslim'], is_stale: false, missed_sessions: 0, stale_reason: null, ...fields,
  });

  it('warns about a stale scan and notes one whose freshness is unknown', () => {
    expect(scanFreshness(scan({ is_stale: true, missed_sessions: 2, stale_reason: 'stale_after_missed_session' })))
      .toEqual({ severity: 'warning', label: 'Stale: 2 missed sessions' });
    expect(scanFreshness(scan({ is_stale: true, missed_sessions: 1 })).label).toBe('Stale: 1 missed session');
    expect(scanFreshness(scan({ is_stale: null, missed_sessions: null, stale_reason: 'calendar_unavailable' })))
      .toEqual({ severity: 'info', label: 'Freshness unknown: market calendar unavailable' });
    expect(scanFreshness(scan({ is_stale: false }))).toBeNull();
  });

  it('sums up the scan and how much of the market it covers, zeros included', () => {
    const coverage = { market_securities: 8, matched_in_scan: 0, missing_from_scan: 7, symbol_unavailable_in_market: 1 };

    expect(scanSummary(scan(), coverage))
      .toBe('Scan of 2026-12-11 · Min, CAN · 0 of 8 matched · 7 missing · 1 without a symbol');
    expect(scanSummary(scan({ as_of_date: null, screener_types: [] }), { ...coverage, symbol_unavailable_in_market: 0 }))
      .toBe('Scan of an unknown date · 0 of 8 matched · 7 missing');
  });
});

describe('market confirmation', () => {
  it('shows a breadth value with its coverage, or why there is none', () => {
    expect(breadthCell({ value: 0, valid_count: 6, eligible_count: 8, reason: null }, formatPercent))
      .toEqual({ value: '0.0%', counts: '6 of 8 with data' });
    expect(breadthCell({ value: 82, valid_count: 6, eligible_count: 8, reason: null }, formatRating))
      .toEqual({ value: '82', counts: '6 of 8 with data' });
    expect(breadthCell({ value: null, valid_count: 3, eligible_count: 8, reason: 'insufficient_breadth_coverage' }, formatPercent))
      .toEqual({ value: 'Needs ≥5 stocks and ≥80% coverage', counts: '3 of 8 with data' });
    expect(breadthCell({ value: null, valid_count: 0, eligible_count: null, reason: 'exposures_not_published' }, formatPercent))
      .toEqual({ value: 'Companies not published', counts: '0 with data' });
  });

  const horizon = (fields) => ({
    start_date: '2026-12-04',
    end_date: '2026-12-11',
    eligible_count: 8,
    priced_count: 7,
    missing_count: 1,
    basket_return: 3,
    reason: null,
    benchmark_return: 1,
    benchmark_reason: null,
    relative_return: 2,
    top_contributor_share: 0.714,
    top_contributor_reason: null,
    ...fields,
  });

  it('reads a horizon as window, basket, benchmark, relative, top contributor and priced members', () => {
    expect(horizonCells(horizon())).toEqual([
      '2026-12-04 to 2026-12-11', '+3.0%', '+1.0%', '+2.0 pp', '71.4%', '7 of 8 (1 missing)',
    ]);
    expect(horizonCells(horizon({ basket_return: 0, benchmark_return: 0, relative_return: 0, top_contributor_share: 0, missing_count: 0 })))
      .toEqual(['2026-12-04 to 2026-12-11', '0.0%', '0.0%', '0.0 pp', '0.0%', '7 of 8']);
  });

  it('explains each missing horizon figure', () => {
    expect(horizonCells(horizon({
      benchmark_return: null, benchmark_reason: 'benchmark_data_unavailable', relative_return: null,
      top_contributor_share: null, top_contributor_reason: 'zero_total_contribution',
    }))).toEqual([
      '2026-12-04 to 2026-12-11', '+3.0%', 'Benchmark data unavailable', 'Benchmark data unavailable',
      'Every member returned 0.0%', '7 of 8 (1 missing)',
    ]);
    expect(horizonCells(horizon({
      priced_count: 0, missing_count: 8, basket_return: null, reason: 'no_priced_members', relative_return: null,
      top_contributor_share: null, top_contributor_reason: 'no_priced_members',
    })).slice(1)).toEqual(['No priced members', '+1.0%', 'No priced members', 'No priced members', '0 of 8 (8 missing)']);
    expect(horizonCells(horizon({
      start_date: null, end_date: null, eligible_count: null, priced_count: 0, missing_count: null,
      basket_return: null, reason: 'calendar_unavailable', benchmark_return: null, benchmark_reason: 'calendar_unavailable',
      relative_return: null, top_contributor_share: null, top_contributor_reason: 'calendar_unavailable',
    }))).toEqual([
      'Market calendar unavailable', 'Market calendar unavailable', 'Market calendar unavailable',
      'Market calendar unavailable', 'Market calendar unavailable', '0 priced',
    ]);
  });

  it('sums up the date, benchmark, prices and scan coverage of a read', () => {
    const view = {
      as_of_date: '2026-12-11',
      benchmark_symbol: 'SPY',
      price_convention: 'adj_close',
      scan_reason: null,
      coverage: { market_securities: 8, matched_in_scan: 6, coverage_ratio: 0.75, reason: null },
    };

    expect(confirmationSummary(view)).toBe('As of 2026-12-11 · Benchmark SPY · Adjusted closes · 6 of 8 in the scan (75.0%)');
    expect(confirmationSummary({ ...view, coverage: { ...view.coverage, matched_in_scan: 0, coverage_ratio: 0 } }))
      .toBe('As of 2026-12-11 · Benchmark SPY · Adjusted closes · 0 of 8 in the scan (0.0%)');
    expect(confirmationSummary({
      ...view,
      as_of_date: null,
      scan_reason: 'no_completed_market_scan',
      coverage: { market_securities: 8, matched_in_scan: null, coverage_ratio: null, reason: null },
    })).toBe('As of an unknown date · Benchmark SPY · Adjusted closes · No completed market scan');
  });
});

describe('price check', () => {
  const view = (rel21, rel63, fields = {}) => ({
    benchmark_symbol: 'SPY',
    horizons: {
      5: { relative_return: 1 },
      21: { relative_return: rel21, eligible_count: 4, top_contributor_share: 0.3 },
      63: { relative_return: rel63 },
    },
    ...fields,
  });

  it('agrees or disagrees only when 21 and 63 sessions point the same way', () => {
    expect(priceVerdict(view(2, 0.1))).toMatchObject({ label: 'Price agrees', color: 'success' });
    expect(priceVerdict(view(-2.7, -33))).toEqual({
      label: 'Price disagrees', color: 'error', rule: 'Basket trails SPY over both 21 and 63 sessions.',
    });
    expect(priceVerdict(view(1, -1))).toMatchObject({ label: 'Mixed', color: 'warning' });
    expect(priceVerdict(view(0, 3))).toMatchObject({ label: 'Mixed' });
    expect(priceVerdict(view(null, 3))).toBeNull();
    expect(priceVerdict(undefined)).toBeNull();
  });

  it('warns about a single-stock basket before a concentrated one', () => {
    const single = { horizons: { 21: { eligible_count: 1, top_contributor_share: 1 } } };
    expect(basketCaveat(single, 'BE')).toBe('Single-stock basket: these are BE’s own returns, not a theme-wide move.');
    expect(basketCaveat(single, null)).toBe('Single-stock basket: these are one stock’s own returns, not a theme-wide move.');
    expect(basketCaveat({ horizons: { 21: { eligible_count: 4, top_contributor_share: 0.514 } } }))
      .toBe('One stock accounts for 51% of absolute 21-session stock-return contributions.');
    expect(basketCaveat(view(1, 1))).toBeNull();
    expect(basketCaveat({ horizons: { 21: { eligible_count: 4, top_contributor_share: null } } })).toBeNull();
  });

  const breadth = (metric) => Object.fromEntries([
    'median_rs_rating', 'stage_2_pct', 'passes_template_pct', 'above_sma50_pct', 'above_sma200_pct',
    'within_10pct_of_52w_high_pct',
  ].map((key, index) => [key, metric(index)]));

  it('says a breadth blocked everywhere for one reason once', () => {
    const blocked = { value: null, valid_count: 1, eligible_count: 1, reason: 'insufficient_breadth_coverage' };
    expect(breadthSummary({ market: 'US', breadth: breadth(() => blocked) }))
      .toBe('Breadth needs at least 5 priced stocks with 80% coverage; this theme has 1 US stock.');
    expect(breadthSummary({ market: 'US', breadth: breadth(() => ({ ...blocked, reason: 'exposures_not_published' })) }))
      .toBe('Breadth: companies not published.');
  });

  it('keeps the tiles when any measure has a value or the reasons differ', () => {
    const blocked = { value: null, valid_count: 3, eligible_count: 8, reason: 'insufficient_breadth_coverage' };
    expect(breadthSummary({ breadth: breadth((index) => (index ? blocked : { ...blocked, value: 0 })) })).toBeNull();
    expect(breadthSummary({ breadth: breadth((index) => (index ? blocked : { ...blocked, reason: 'calendar_unavailable' })) }))
      .toBeNull();
    expect(breadthSummary({ breadth: {} })).toBeNull();
  });

  it('colours gains and losses and leaves zero neutral', () => {
    expect([signColor(0.1), signColor(-0.1), signColor(0)]).toEqual(['success.main', 'error.main', 'text.primary']);
  });
});
