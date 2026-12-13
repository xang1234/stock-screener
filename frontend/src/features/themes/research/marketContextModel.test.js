import { describe, expect, it } from 'vitest';
import {
  formatPercent,
  formatRating,
  formatReturn,
  formatShare,
  formatSpread,
  reasonText,
  scanFreshness,
  scanRowsByCompany,
  scanStatus,
  scanSummary,
  setupText,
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
