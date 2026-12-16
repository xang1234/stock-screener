import { describe, expect, it } from 'vitest';
import {
  buildRotationView,
  directionOf,
  formatPoints,
  levelOf,
  trailSegments,
} from './rotationModel';
import {
  FUND, NEWS, TECH, change, rotationPayload, rotationTheme, trailPoint,
} from './rotationFixtures';

function view(themes, axis = 'technical') {
  return buildRotationView(rotationPayload(themes), themes.map((theme) => ({ id: theme.economic_theme_id })), axis);
}

describe('rotation thresholds', () => {
  it('labels high at the 75th percentile and low below the 50th', () => {
    expect([75, 74.9, 50, 49.9, 0, 100].map(levelOf)).toEqual(['high', 'mid', 'mid', 'low', 'low', 'high']);
    expect(levelOf(null)).toBeNull();
  });

  it('calls a move rising or falling at ten percentile points', () => {
    expect([10, 9.9, 0, -9.9, -10].map(directionOf)).toEqual(['rising', 'steady', 'steady', 'steady', 'falling']);
    expect(directionOf(null)).toBeNull();
  });

  it('shows truncated values so a label never disagrees with its number', () => {
    expect([74.96, 75, 23.333333333333332, 2.3, 100, 0].map((value) => formatPoints(value))).toEqual(
      ['74.9', '75', '23.3', '2.3', '100', '0'],
    );
    expect([9.96, 10, -10, -9.96, 0].map((value) => formatPoints(value, true))).toEqual(
      ['+9.9', '+10', '−10', '−9.9', '0'],
    );
  });
});

describe('divergence labels', () => {
  it('names a high/low split and opposite moves in neutral words', () => {
    const [row] = view([
      rotationTheme('a', { fund: 75, tech: { p: 49.9, d7: -10 }, news: { p: 60, d7: 10 } }),
    ]).rows;

    expect(row.labels).toEqual(['High fundamentals, low technicals', 'Rising news flow, falling technicals']);
    for (const label of row.labels) expect(label).not.toMatch(/buy|sell|bull|bear|opportunit|avoid|strong|weak/i);
  });

  it('finds no split just inside the thresholds', () => {
    const [row] = view([
      rotationTheme('a', { fund: 74.9, tech: { p: 50, d7: -9.9 }, news: { p: 60, d7: 9.9 } }),
    ]).rows;

    expect(row.labels).toEqual([]);
  });

  it('never labels a suppressed or missing change', () => {
    const gap = change(null, { reason: 'gap_in_history', baseline_percentile: 40 });
    const [row] = view([rotationTheme('a', { fund: 80, tech: { p: 20, d7: gap } })]).rows;

    expect(row.channels[TECH].changes['7d']).toMatchObject({ change: null, direction: null, reason: 'gap_in_history' });
    expect(row.labels).toEqual(['High fundamentals, low technicals']);
    expect(row.channels[NEWS].level).toBeNull();
  });
});

describe('buildRotationView', () => {
  it('keeps market strength on its own axis', () => {
    const themes = [
      rotationTheme('a', { fund: 80, tech: 30, strength: { rel_return_21d: 4.2, rel_return_63d: -1.5 } }),
      rotationTheme('b', { fund: 20, tech: 90 }),
    ];

    const evidence = view(themes, 'technical');
    const market = view(themes, 'rel21');

    expect(evidence.plotted.map((row) => [row.id, row.x, row.y])).toEqual([['a', 80, 30], ['b', 20, 90]]);
    expect(market.plotted.map((row) => [row.id, row.x, row.y])).toEqual([['a', 80, 4.2]]);
    expect(market.unplotted.map((row) => row.id)).toEqual(['b']);
    expect(market.axis).toMatchObject({ key: 'rel21', market: true });
    expect(view(themes, 'rel63').plotted[0].y).toBe(-1.5);
    expect(view(themes, 'unknown-axis').axis.key).toBe('technical');
  });

  it('only shows themes the overview filters kept', () => {
    const themes = [rotationTheme('a', { fund: 80, tech: 30 }), rotationTheme('b', { fund: 20, tech: 90 })];

    const filtered = buildRotationView(rotationPayload(themes), [{ id: 'b' }], 'technical');

    expect(filtered.rows.map((row) => row.id)).toEqual(['b']);
  });

  it('marks the narrative rank move with a shape as well as a colour', () => {
    const moved = (rankChange) => rotationTheme(`r${rankChange}`, {
      fund: 50, tech: 50, news: { p: 50, d7: change(0, { rank_change: rankChange }) },
    });

    const rows = view([moved(2), moved(-1), moved(0), rotationTheme('none', { fund: 50, tech: 50 })]).rows;

    expect(Object.fromEntries(rows.map((row) => [row.id, row.narrativeMove]))).toEqual({
      r2: 'up', 'r-1': 'down', r0: 'flat', none: 'unknown',
    });
  });

  it('counts each label, opposite moves and themes with a split', () => {
    const { counts } = view([
      rotationTheme('a', { fund: 90, tech: 10, news: { p: 60, d7: 12 } }),
      rotationTheme('b', { fund: 76, tech: 40, news: { p: 60, d7: -11 } }),
      rotationTheme('c', { fund: 60, tech: 60 }),
    ]);

    expect(counts).toEqual({
      shown: 3,
      split: 2,
      labels: [{ label: 'High fundamentals, low technicals', count: 2 }],
      moves: {
        [FUND]: { rising: 0, falling: 0 },
        [TECH]: { rising: 0, falling: 0 },
        [NEWS]: { rising: 1, falling: 1 },
      },
    });
  });

  it('orders themes with a split first, then by news flow percentile', () => {
    const rows = view([
      rotationTheme('quiet', { fund: 60, tech: 60, news: 99 }),
      rotationTheme('split', { fund: 90, tech: 10, news: 10 }),
      rotationTheme('loud', { fund: 60, tech: 60, news: 70 }),
    ]).rows;

    expect(rows.map((row) => row.id)).toEqual(['split', 'quiet', 'loud']);
  });
});

describe('trailSegments', () => {
  it('splits a trail at history breaks and missing values', () => {
    const trail = [
      trailPoint(1, 10, 20),
      trailPoint(2, 15, 25),
      trailPoint(3, 20, null),
      trailPoint(4, 30, 40),
      trailPoint(5, 35, 45, { breakBefore: 'gap_in_history' }),
      trailPoint(6, 40, 50),
    ];

    expect(trailSegments(trail).map((segment) => segment.map((point) => point.at.slice(8, 10)))).toEqual([
      ['01', '02'],
      ['04'],
      ['05', '06'],
    ]);
    expect(trailSegments(trail)[0][0]).toMatchObject({ x: 10, y: 20 });
  });
});
