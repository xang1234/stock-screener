import { describe, expect, it } from 'vitest';
import {
  breadthChangeCells,
  gapText,
  historyChart,
  historyTable,
  indexBasis,
  latestReturns,
  scanCoverage,
} from './marketHistoryModel';

const point = (session_date, fields = {}) => ({
  session_date,
  rebalanced: false,
  eligible_count: 8,
  priced_count: 8,
  missing_count: 0,
  reason: null,
  basket_index: 100,
  benchmark_index: 100,
  index_base_date: '2026-12-01',
  benchmark_index_base_date: '2026-12-01',
  ...fields,
});

// The basket starts before the benchmark has a close, misses one session and rebalances twice.
const series = [
  point('2026-12-01', { rebalanced: true, benchmark_index: null, benchmark_index_base_date: null }),
  point('2026-12-02', { basket_index: 103, benchmark_index_base_date: '2026-12-02' }),
  point('2026-12-03', { basket_index: 101.5, benchmark_index: 100.5, benchmark_index_base_date: '2026-12-02' }),
  point('2026-12-04', {
    basket_index: null, reason: 'member_price_missing', priced_count: 7, missing_count: 1,
    benchmark_index: 101, benchmark_index_base_date: '2026-12-02',
  }),
  point('2026-12-05', { rebalanced: true, basket_index: 102, benchmark_index: 101, benchmark_index_base_date: '2026-12-02' }),
];

// The chain breaks at a rebalance whose outgoing basket has no exit close, so both indexes restart.
const restarted = [
  point('2026-12-01'),
  point('2026-12-02', { basket_index: 104, benchmark_index: 101 }),
  point('2026-12-03', {
    rebalanced: true, basket_index: 100, benchmark_index: 100,
    index_base_date: '2026-12-03', benchmark_index_base_date: '2026-12-03',
  }),
  point('2026-12-04', {
    basket_index: 98, benchmark_index: 99, index_base_date: '2026-12-03', benchmark_index_base_date: '2026-12-03',
  }),
];

describe('historyChart', () => {
  it('keeps nulls out of the lines so a missing session breaks them, and marks rebalances', () => {
    const chart = historyChart(series);

    expect(chart.basketLines).toEqual(['basket_0']);
    expect(chart.benchmarkLines).toEqual(['benchmark_0']);
    expect(chart.rows).toEqual([
      { session_date: '2026-12-01', basket_0: 100 },
      { session_date: '2026-12-02', basket_0: 103, benchmark_0: 100 },
      { session_date: '2026-12-03', basket_0: 101.5, benchmark_0: 100.5 },
      { session_date: '2026-12-04', benchmark_0: 101 },
      { session_date: '2026-12-05', basket_0: 102, benchmark_0: 101 },
    ]);
    expect(chart.rebalances).toEqual(['2026-12-01', '2026-12-05']);
  });

  it('starts a new line when the chain restarts at 100 instead of joining the old level', () => {
    const chart = historyChart(restarted);

    expect(chart.basketLines).toEqual(['basket_0', 'basket_1']);
    expect(chart.benchmarkLines).toEqual(['benchmark_0', 'benchmark_1']);
    expect(chart.rows.map((row) => Object.keys(row).sort())).toEqual([
      ['basket_0', 'benchmark_0', 'session_date'],
      ['basket_0', 'benchmark_0', 'session_date'],
      ['basket_1', 'benchmark_1', 'session_date'],
      ['basket_1', 'benchmark_1', 'session_date'],
    ]);
  });
});

describe('indexBasis', () => {
  it('names both base dates when the benchmark starts later than the basket', () => {
    expect(indexBasis(series, '2800.HK'))
      .toBe('Basket indexed to 100 on 2026-12-01; 2800.HK on 2026-12-02, its first close after that.');
  });

  it('shares one date when the bases match, and lists restarts', () => {
    expect(indexBasis(restarted, 'SPY'))
      .toBe('Basket and SPY indexed to 100 on 2026-12-01. The chain restarted at 100 on 2026-12-03.');
  });

  it('discloses when a restarted segment has a later or missing benchmark base date', () => {
    const lateRestart = [
      point('2026-12-01'),
      point('2026-12-02', { basket_index: 102, benchmark_index: 101 }),
      point('2026-12-03', {
        rebalanced: true,
        basket_index: 100,
        index_base_date: '2026-12-03',
        benchmark_index: null,
        benchmark_index_base_date: null,
      }),
      point('2026-12-04', {
        basket_index: 101,
        index_base_date: '2026-12-03',
        benchmark_index: 100,
        benchmark_index_base_date: '2026-12-04',
      }),
    ];
    expect(indexBasis(lateRestart, 'SPY'))
      .toBe('Basket and SPY indexed to 100 on 2026-12-01. The chain restarted at 100 on 2026-12-03 (SPY on 2026-12-04).');
  });

  it('says when the benchmark has no close in the chain, or there is no basket value at all', () => {
    expect(indexBasis([point('2026-12-01', { benchmark_index: null, benchmark_index_base_date: null })], 'SPY'))
      .toBe('Basket indexed to 100 on 2026-12-01; SPY has no close to index from.');
    expect(indexBasis([point('2026-12-01', { basket_index: null, index_base_date: null })], 'SPY'))
      .toBe('No basket value in this window.');
  });
});

describe('gapText', () => {
  it('counts sessions without a basket value and says why', () => {
    expect(gapText(series)).toBe('1 session without a basket value (member price missing); the line breaks there.');
    expect(gapText(restarted)).toBeNull();
  });
});

describe('historyTable', () => {
  it('notes rebalances, gaps and restarts per session, never showing a gap as zero', () => {
    expect(historyTable(series)).toEqual([
      { date: '2026-12-01', basket: '100.0', benchmark: '—', priced: '8 of 8', note: 'Rebalanced' },
      { date: '2026-12-02', basket: '103.0', benchmark: '100.0', priced: '8 of 8', note: '' },
      { date: '2026-12-03', basket: '101.5', benchmark: '100.5', priced: '8 of 8', note: '' },
      { date: '2026-12-04', basket: '—', benchmark: '101.0', priced: '7 of 8', note: 'Gap: member price missing' },
      { date: '2026-12-05', basket: '102.0', benchmark: '101.0', priced: '8 of 8', note: 'Rebalanced' },
    ]);
    expect(historyTable(restarted).map((row) => row.note)).toEqual(['', '', 'Rebalanced · Restarted at 100', '']);
  });
});

const horizon = (fields) => ({
  start_date: '2026-11-03',
  basket_return: 3,
  reason: null,
  benchmark_return: 1,
  benchmark_reason: null,
  relative_return: 2,
  top_contributor_share: 0.7142857,
  top_contributor_reason: null,
  ...fields,
});

describe('latestReturns', () => {
  it('dates each horizon and keeps zero returns and shares as values', () => {
    const latest = {
      session_date: '2026-12-11',
      returns: {
        63: horizon({
          start_date: null, basket_return: null, reason: 'insufficient_history', benchmark_return: null,
          benchmark_reason: 'insufficient_history', relative_return: null, top_contributor_share: null,
          top_contributor_reason: 'insufficient_history',
        }),
        5: horizon({ start_date: '2026-12-04' }),
        21: horizon({
          basket_return: 0, benchmark_return: 0, relative_return: 0, top_contributor_share: 0,
        }),
      },
    };

    expect(latestReturns(latest, 'SPY')).toEqual([
      {
        sessions: '5',
        window: '5 sessions · 2026-12-04 to 2026-12-11',
        relative: '+2.0 pp vs SPY',
        detail: 'Basket +3.0% · SPY +1.0%',
        top: 'Top contributor 71.4% of absolute contributions',
      },
      {
        sessions: '21',
        window: '21 sessions · 2026-11-03 to 2026-12-11',
        relative: '0.0 pp vs SPY',
        detail: 'Basket 0.0% · SPY 0.0%',
        top: 'Top contributor 0.0% of absolute contributions',
      },
      {
        sessions: '63',
        window: '63 sessions · Insufficient history',
        relative: 'Insufficient history',
        detail: null,
        top: 'Top contributor share unavailable: insufficient history',
      },
    ]);
  });

  it('gives the reason when no stock moved, rather than a share', () => {
    const [row] = latestReturns({
      session_date: '2026-12-11',
      returns: { 5: horizon({ top_contributor_share: null, top_contributor_reason: 'zero_total_contribution' }) },
    }, 'SPY');
    expect(row.top).toBe('Top contributor share unavailable: every member returned 0.0%');
  });

  it('keeps the measured side when only the benchmark is missing', () => {
    const [row] = latestReturns({
      session_date: '2026-12-11',
      returns: {
        5: horizon({ benchmark_return: null, benchmark_reason: 'benchmark_price_missing', relative_return: null }),
      },
    }, 'SPY');
    expect(row.relative).toBe('Benchmark price missing');
    expect(row.detail).toBe('Basket +3.0% · SPY benchmark price missing');
  });
});

describe('breadthChangeCells', () => {
  it('keeps a zero change and discloses turnover', () => {
    expect(breadthChangeCells({
      value: 0, valid_count: 6, eligible_count: 6, reason: null, added_count: 1, removed_count: 2,
    })).toEqual({ value: '0.0 pp', detail: '6 of 6 names held both days · 1 added, 2 removed' });
  });

  it('explains a blocked change and unknown turnover', () => {
    expect(breadthChangeCells({
      value: null, valid_count: 0, eligible_count: null, reason: 'insufficient_history', added_count: null, removed_count: null,
    })).toEqual({ value: 'Insufficient history', detail: 'Turnover unknown' });
  });
});

describe('scanCoverage', () => {
  it('counts members the session scan rated, or says there was no scan', () => {
    expect(scanCoverage({ scan_id: 'scan-1', breadth: { median_rs: { valid_count: 6, eligible_count: 8, reason: null } } }))
      .toBe('6 of 8 with an RS rating');
    expect(scanCoverage({ scan_id: 'scan-1', breadth: { median_rs: { valid_count: 0, eligible_count: 8, reason: null } } }))
      .toBe('0 of 8 with an RS rating');
    expect(scanCoverage({ scan_id: null, breadth: { median_rs: { valid_count: 0, eligible_count: 8, reason: 'no_scan_for_session' } } }))
      .toBe('No scan dated to this session');
  });
});
