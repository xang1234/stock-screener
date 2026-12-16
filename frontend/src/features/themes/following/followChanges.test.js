import { describe, expect, it } from 'vitest';
import { describeChanges, historyDays } from './followChanges';

const GEN_1 = '30000000-0000-4000-8000-000000000001';
const GEN_2 = '30000000-0000-4000-8000-000000000002';
const GEN_3 = '30000000-0000-4000-8000-000000000003';
const MEMORY = '20000000-0000-4000-8000-000000000001';
const OLD = '20000000-0000-4000-8000-000000000003';

const ranked = (rank) => ({ eligible: true, rank, tied_count: 1 });
const member = (securityId, symbol, market) => ({
  security_id: securityId, canonical_symbol: symbol, market, exposure_kinds: ['supplier'],
});
const observation = (fields = {}) => ({
  economic_theme_id: MEMORY,
  display_name: 'AI Memory',
  lifecycle: 'provisional',
  rankings: { broad_confirmation: ranked(12), technical_attention: ranked(3) },
  members: [member(7, '0700.HK', 'HK'), member(8, 'MU', 'US')],
  source_refs: { source_family_ids: ['f1'], development_observation_ids: ['d1'], signal_ids: ['s1'] },
  ...fields,
});
const generation = (generationId, day, observations, fields = {}) => ({
  generation_id: generationId,
  published_at: `2026-12-${day}T14:30:00+00:00`,
  metrics_formula_version: 'v3',
  ranking_cohorts: {
    broad_confirmation: { status: 'known', size: 38 },
    technical_attention: { status: 'known', size: 20 },
  },
  status: observations.length ? 'observed' : 'absent',
  observations,
  ...fields,
});
const historyOf = (generations, gaps = []) => ({ canonical_economic_theme_id: MEMORY, generations, gaps });
const followOf = (fields = {}) => ({
  themeId: MEMORY, market: 'US', lastSeenGenerationId: GEN_1, mergedFrom: [], ...fields,
});
const texts = (result) => result.changes;

describe('describeChanges', () => {
  it('says so when history does not reach the publication last seen', () => {
    const history = historyOf([generation(GEN_2, 11, [observation()]), generation(GEN_3, 12, [observation()])]);

    expect(describeChanges(history, followOf(), GEN_3)).toEqual({
      status: 'unavailable',
      reason: 'History does not reach back to the publication you last saw.',
    });
  });

  it('says so when the current publication is not in history yet', () => {
    const history = historyOf([generation(GEN_1, 10, [observation()])]);

    expect(describeChanges(history, followOf(), GEN_3)).toEqual({
      status: 'unavailable',
      reason: 'History has not recorded the current publication yet.',
    });
  });

  it('reports lifecycle, comparable rank shifts, membership in the followed market and new evidence', () => {
    const history = historyOf([
      generation(GEN_1, 10, [observation()]),
      generation(GEN_2, 11, [observation()]),
      generation(GEN_3, 12, [observation({
        lifecycle: 'established',
        rankings: { broad_confirmation: ranked(8), technical_attention: ranked(3) },
        members: [member(7, '0700.HK', 'HK'), member(9, '0005.HK', 'HK'), member(10, 'NVDA', 'US'), member(11, 'AMD', 'US')],
        source_refs: { source_family_ids: ['f1', 'f2'], development_observation_ids: ['d1', 'd2', 'd3'], signal_ids: ['s1'] },
      })], { ranking_cohorts: { broad_confirmation: { status: 'known', size: 40 }, technical_attention: { status: 'known', size: 21 } } }),
    ]);

    const result = describeChanges(history, followOf(), GEN_3);

    expect(result.status).toBe('ok');
    expect(result.notes).toEqual([]);
    expect(texts(result)).toEqual([
      'Lifecycle: Provisional → Established',
      'Confirmed rank #12 of 38 → #8 of 40',
      'Added 2 US stocks: NVDA, AMD',
      'Removed 1 US stock: MU',
      '2 new developments',
      '1 new source family',
    ]);
  });

  it('compares members in every market for a follow without one, keeping symbols as published', () => {
    const history = historyOf([
      generation(GEN_1, 10, [observation({ members: [] })]),
      generation(GEN_2, 11, [observation({ members: [member(7, '0700.HK', 'HK')] })]),
    ]);

    expect(texts(describeChanges(history, followOf({ market: null }), GEN_2))).toEqual(['Added 1 stock: 0700.HK']);
  });

  it('lists nothing when nothing tracked changed', () => {
    const history = historyOf([generation(GEN_1, 10, [observation()]), generation(GEN_2, 11, [observation()])]);

    expect(describeChanges(history, followOf(), GEN_2)).toEqual({ status: 'ok', changes: [], notes: [] });
  });

  it('never compares ranks across a methodology change', () => {
    const history = historyOf([
      generation(GEN_1, 10, [observation()]),
      generation(GEN_2, 11, [observation()], { metrics_formula_version: 'v4' }),
      generation(GEN_3, 12, [observation({ rankings: { broad_confirmation: ranked(1) } })], { metrics_formula_version: 'v4' }),
    ]);

    const result = describeChanges(history, followOf(), GEN_3);

    expect(texts(result)).toEqual([]);
    expect(result.notes).toEqual(['The ranking method changed since you last looked, so ranks are not compared.']);
  });

  it('skips a lens whose ranked group was not verified', () => {
    const history = historyOf([
      generation(GEN_1, 10, [observation()]),
      generation(GEN_2, 11, [observation({ rankings: { broad_confirmation: ranked(2), technical_attention: ranked(1) } })], {
        ranking_cohorts: { broad_confirmation: { status: 'unknown', size: null }, technical_attention: { status: 'known', size: 20 } },
      }),
    ]);

    const result = describeChanges(history, followOf(), GEN_2);

    expect(texts(result)).toEqual(['Technicals rank #3 of 20 → #1 of 20']);
    expect(result.notes).toEqual(['Some ranked groups could not be verified, so their ranks are not compared.']);
  });

  it('compares a merged follow against its baseline source even when the target also existed then', () => {
    const history = historyOf([
      generation(GEN_1, 10, [
        observation({ economic_theme_id: MEMORY, display_name: 'AI Memory', members: [member(8, 'MU', 'US'), member(10, 'NVDA', 'US')] }),
        observation({ economic_theme_id: OLD, display_name: 'HBM Memory', members: [member(8, 'MU', 'US')] }),
      ]),
      generation(GEN_2, 11, [observation({ rankings: { broad_confirmation: ranked(1) }, members: [member(8, 'MU', 'US'), member(10, 'NVDA', 'US')] })]),
    ]);

    const result = describeChanges(
      history,
      followOf({ lastSeenThemeId: OLD, mergedFrom: [{ themeId: OLD, name: 'HBM Memory' }] }),
      GEN_2,
    );

    expect(texts(result)).toEqual(['Added 1 US stock: NVDA']);
    expect(result.notes).toEqual(['Ranks are not compared across the merge.']);
  });

  it('compares a merged follow with the theme last seen, but not its ranks', () => {
    const history = historyOf([
      generation(GEN_1, 10, [observation({ economic_theme_id: OLD, display_name: 'HBM Memory', members: [member(8, 'MU', 'US')] })]),
      generation(GEN_2, 11, [observation({ rankings: { broad_confirmation: ranked(1) }, members: [member(8, 'MU', 'US'), member(10, 'NVDA', 'US')] })]),
    ]);

    const result = describeChanges(history, followOf({ mergedFrom: [{ themeId: OLD, name: 'HBM Memory' }] }), GEN_2);

    expect(texts(result)).toEqual(['Added 1 US stock: NVDA']);
    expect(result.notes).toEqual(['Ranks are not compared across the merge.']);
  });

  it('reports a theme missing from the current publication and history gaps since last seen', () => {
    const history = historyOf(
      [generation(GEN_1, 10, [observation()]), generation(GEN_3, 12, [])],
      [{ start: '2026-12-11T14:30:00+00:00', end: '2026-12-12T14:30:00+00:00', reason: 'generation_not_captured' }],
    );

    const result = describeChanges(history, followOf(), GEN_3);

    expect(texts(result)).toEqual(['Not in the current publication']);
    expect(result.notes).toEqual(['Some publications since you last looked are missing from history.']);
  });

  it('reports when a theme gains or loses a rank in a verified lens', () => {
    const unranked = { eligible: false, rank: null, tied_count: null };
    const history = historyOf([
      generation(GEN_1, 10, [observation({
        rankings: { broad_confirmation: unranked, technical_attention: ranked(3) },
      })]),
      generation(GEN_2, 11, [observation({
        rankings: { broad_confirmation: ranked(6), technical_attention: unranked },
      })], {
        ranking_cohorts: {
          broad_confirmation: { status: 'known', size: 40 },
          technical_attention: { status: 'known', size: 20 },
        },
      }),
    ]);

    const result = describeChanges(history, followOf(), GEN_2);

    expect(texts(result)).toEqual([
      'Entered Confirmed at #6 of 40',
      'Left Technicals (was #3 of 20)',
    ]);
    expect(result.notes).toEqual([]);
  });

  it('ignores evidence sources one side did not record', () => {
    const history = historyOf([
      generation(GEN_1, 10, [observation({ source_refs: null })]),
      generation(GEN_2, 11, [observation({ source_refs: { source_family_ids: ['f9'], development_observation_ids: [], signal_ids: ['s2'] } })]),
    ]);

    expect(texts(describeChanges(history, followOf(), GEN_2))).toEqual([]);
  });
});

describe('historyDays', () => {
  it('reaches one day past the publication last seen, within the API bound', () => {
    const now = Date.parse('2026-12-12T15:00:00Z');

    expect(historyDays('2026-12-10T14:30:00+00:00', now)).toBe(4);
    expect(historyDays('2024-01-01T00:00:00+00:00', now)).toBe(366);
    expect(historyDays(null, now)).toBeUndefined();
  });
});
