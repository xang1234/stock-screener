import { describe, expect, it } from 'vitest';
import {
  briefingMarkets, followedSessions, formatSessionDate, itemLinkState, itemPath, itemText, staleNote,
} from './briefingModel';

const GEN = '30000000-0000-4000-8000-000000000002';
const theme = (index) => `20000000-0000-4000-8000-${String(index).padStart(12, '0')}`;
const follow = (themeId, market = 'US') => ({ themeId, market, mergedFrom: [] });
const item = (themeId, type, ref, extra = {}) => ({
  item_id: `${themeId}|US|2026-12-11|${type}|${ref}`,
  item_type: type,
  item_ref_id: String(ref),
  economic_theme_id: themeId,
  published_economic_theme_id: themeId,
  display_name: 'Theme',
  market: 'US',
  session_date: '2026-12-11',
  generation_id: GEN,
  scan_id: null,
  detail: {},
  ...extra,
});
const briefing = (sessions, extra = {}) => ({
  market: 'US',
  days: 7,
  redirects: [],
  market_data: { is_stale: false },
  sessions,
  ...extra,
});

describe('briefingModel', () => {
  it('reads each followed market once, using the catalog market for a follow saved without one', () => {
    expect(briefingMarkets([follow(theme(1)), follow(theme(2), 'HK'), follow(theme(3), null), follow(theme(4))], 'US'))
      .toEqual(['HK', 'US']);
  });

  it('keeps only followed themes from a 60-theme batch, follows merges and drops quiet sessions', () => {
    const merged = theme(99);
    const follows = [
      ...Array.from({ length: 49 }, (_, index) => follow(theme(index))),
      follow(merged),
      follow(theme(55), 'HK'),
    ];
    const items = Array.from({ length: 60 }, (_, index) => item(theme(index), 'material_fact', index));
    const result = followedSessions([
      briefing(
        [
          { session_date: '2026-12-11', items, suppressed: [] },
          { session_date: '2026-12-10', items: [item(theme(70), 'material_fact', 70)], suppressed: [] },
          {
            session_date: '2026-12-09',
            items: [],
            suppressed: [{ item_type: 'profile_pass', reason: 'strategy_changed' }],
          },
        ],
        { redirects: [{ source_theme_id: merged, canonical_theme_id: theme(50) }] },
      ),
    ], follows, 'US');

    expect(result.map((session) => [session.sessionDate, session.market, session.items.length])).toEqual([
      ['2026-12-11', 'US', 50],
      ['2026-12-09', 'US', 0],
    ]);
    expect(result[0].items.map((row) => row.economic_theme_id)).toContain(theme(50));
    expect(result[0].items.map((row) => row.economic_theme_id)).not.toContain(theme(55));
    expect(result[1].notes).toEqual(['Saved-profile passes not compared: the scan strategy changed.']);
  });

  it('keeps missing-scan suppression notes visible when the latest scan is current', () => {
    const result = followedSessions([
      briefing([
        {
          session_date: '2026-12-11',
          items: [],
          suppressed: [{ item_type: 'stage2_entry', reason: 'no_previous_session_scan' }],
        },
      ], { market_data: { is_stale: false, scan_id: 'scan-1' } }),
    ], [follow(theme(1))], 'US');

    expect(result).toEqual([{
      market: 'US',
      sessionDate: '2026-12-11',
      items: [],
      notes: ['No scan of the previous session to compare against.'],
    }]);
  });

  it('matches retained merge aliases and scopes member_scan_unavailable to followed themes', () => {
    const oldId = theme(88);
    const newId = theme(89);
    const unrelatedId = theme(90);
    const reconciledFollow = {
      themeId: newId,
      market: 'US',
      lastSeenThemeId: oldId,
      mergedFrom: [{ themeId: oldId, name: 'Old Name' }],
    };
    const result = followedSessions([
      briefing([
        {
          session_date: '2026-12-11',
          items: [item(oldId, 'material_fact', 1)],
          suppressed: [
            { item_type: 'stage2_entry', reason: 'member_scan_unavailable', economic_theme_id: oldId, missing_count: 1 },
            { item_type: 'stage2_entry', reason: 'member_scan_unavailable', economic_theme_id: unrelatedId, missing_count: 2 },
          ],
        },
        {
          session_date: '2026-12-10',
          items: [],
          suppressed: [
            { item_type: 'stage2_entry', reason: 'member_scan_unavailable', economic_theme_id: unrelatedId, missing_count: 1 },
          ],
        },
      ], { market_data: { is_stale: false, scan_id: 'scan-1' } }),
    ], [reconciledFollow], 'US');

    expect(result).toHaveLength(1);
    expect(result[0].items.map((row) => row.economic_theme_id)).toEqual([oldId]);
    expect(result[0].notes).toEqual([
      'Some theme members were absent from one of the compared scans, so their stock comparisons were skipped.',
    ]);
    expect(itemLinkState(item(oldId, 'stage2_entry', 5, { market: 'HK', published_economic_theme_id: oldId }))).toEqual({
      companyAction: { themeId: oldId, scope: 'all', market: 'HK', selected: [] },
    });
  });

  it('describes each change in plain words without a direction', () => {
    expect(itemText(item(theme(1), 'material_fact', 1, { detail: { summary: 'Capacity doubled' } })))
      .toBe('Capacity doubled');
    expect(itemText(item(theme(1), 'adverse_evidence', 2, { detail: { summary: null, adverse_reason: 'status_denied' } })))
      .toBe('Reported as denied');
    expect(itemText(item(theme(1), 'breadth_change', 'pct_above_50ma', {
      detail: { value: -12.5, sessions: 5, valid_count: 8, eligible_count: 10, added_count: 1, removed_count: 0 },
    }))).toBe('Members above their 50-day average: -12.5 points over 5 sessions (8 of 10 measured; 1 added, 0 removed)');
    expect(itemText(item(theme(1), 'stage2_entry', 700, { detail: { canonical_symbol: '0700.HK', previous_stage: 1 } })))
      .toBe('0700.HK entered Stage 2 (was Stage 1)');
    expect(itemText(item(theme(1), 'profile_pass', 1, { detail: { canonical_symbol: 'MU' } })))
      .toBe('MU newly passes the saved profile');
  });

  it('links evidence to the pinned publication under the ID it was published with', () => {
    const merged = item(theme(2), 'material_fact', 1, { published_economic_theme_id: theme(9) });
    expect(itemPath(merged)).toBe(`/themes/${theme(9)}?generation=${GEN}&section=evidence`);
    expect(itemPath(item(theme(2), 'stage2_entry', 5))).toBe(`/themes/${theme(2)}?generation=${GEN}&section=companies`);
  });

  it('says when market data is stale or missing', () => {
    expect(staleNote(briefing([]))).toBeNull();
    expect(staleNote(briefing([], {
      market_data: { is_stale: true, scan_id: 'scan-1', scan_as_of_date: '2026-12-09', missed_sessions: 2 },
    }))).toBe('US market data is stale: the latest scan is from Wed, Dec 9, 2 sessions behind.');
    expect(staleNote(briefing([], { market_data: { is_stale: true, scan_id: null } })))
      .toBe('US has no completed market scan in the last 7 sessions, so stock changes are missing.');
    expect(formatSessionDate('2026-12-11')).toBe('Fri, Dec 11');
  });
});
