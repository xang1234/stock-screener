import { describe, expect, it } from 'vitest';
import {
  SECTIONS,
  backTarget,
  evidenceSentence,
  exposureLabel,
  formatStrength,
  isBoilerplateDefinition,
  openedFrom,
  parseSection,
  rankHistory,
  safeHttpUrl,
  sectionCounts,
  splitByDate,
  themePath,
} from './researchModel';

describe('research model', () => {
  it('builds pinned, sectioned theme links and falls back to the overview section', () => {
    expect(themePath('theme 1', 'gen-1', 'companies')).toBe('/themes/theme%201?generation=gen-1&section=companies');
    expect(themePath('theme-1', null)).toBe('/themes/theme-1');
    expect(parseSection('evidence')).toBe('evidence');
    expect(parseSection('settings')).toBe('overview');
    expect(parseSection(null)).toBe('overview');
    expect(parseSection('companies')).toBe('companies');
    expect(SECTIONS.map(({ label }) => label)).toEqual(['Overview', 'Stocks', 'Developments', 'Evidence', 'Related']);
  });

  it('counts each tab from the payload, keeping zero apart from not published', () => {
    expect(sectionCounts({
      exposures: [{}, {}], developments: [], evidence: { source_family_count: 0 }, relationships: [{}],
    })).toEqual({ companies: 2, developments: 0, evidence: 0, relationships: 1 });
    expect(sectionCounts({ evidence: null })).toEqual({
      companies: null, developments: null, evidence: null, relationships: null,
    });
  });

  it('hides only a missing or boilerplate definition', () => {
    expect(isBoilerplateDefinition('Economic exposure to Inference.')).toBe(true);
    expect(isBoilerplateDefinition('  ')).toBe(true);
    expect(isBoilerplateDefinition(null)).toBe(true);
    expect(isBoilerplateDefinition('Demand for low-latency model serving.')).toBe(false);
  });

  it('says what the evidence is built from, zero as none yet and null as not published', () => {
    expect(evidenceSentence({
      source_family_count: 17, direct_observation_count: 15, derived_observation_count: 2,
      development_count: 0, signal_count: 0, latest_signal_at: null,
    })).toBe('Built from 17 independent sources: 15 first-hand, 2 derived · no developments yet · no dated signals yet');
    expect(evidenceSentence({ source_family_count: 1, development_count: 1, signal_count: null }))
      .toBe('Built from 1 independent source · 1 development · dated signals not published');
    expect(evidenceSentence(null))
      .toBe('Independent sources not published · developments not published · dated signals not published');
  });

  it('labels an exposure, keeping a rated zero apart from a strength never rated', () => {
    expect(exposureLabel({ exposure_kind: 'supplier', exposure_strength: 0, directness: 'direct' }))
      .toBe('Supplier · strength 0.00 · Direct');
    expect(exposureLabel({ exposure_kind: null, exposure_strength: null })).toBe('Unclassified · strength not rated');
  });

  it('returns to the opening page, or the overview for a direct visit', () => {
    const state = openedFrom({ pathname: '/scan', search: '?symbols=0700.HK' }, 'Scan', { scrollY: 40 });
    expect(backTarget(state)).toEqual({ to: '/scan?symbols=0700.HK', label: 'Scan', state: { scrollY: 40 } });
    expect(backTarget(null)).toEqual({ to: '/themes', label: 'Economic Themes', state: undefined });
  });

  it('dates only rows with a published date, newest first including fractional seconds', () => {
    const rows = [
      { id: 'old', at: '2026-11-30T10:00:00+00:00' },
      { id: 'undated', at: null },
      { id: 'whole', at: '2026-12-01T10:00:00+00:00' },
      { id: 'fractional', at: '2026-12-01T10:00:00.100000+00:00' },
    ];
    const { dated, undated } = splitByDate(rows, 'at');
    expect(dated.map((row) => row.id)).toEqual(['fractional', 'whole', 'old']);
    expect(undated.map((row) => row.id)).toEqual(['undated']);
  });

  it.each([
    ['https://example.com/a?b=1', 'https://example.com/a?b=1'],
    ['http://example.com', 'http://example.com'],
    ['javascript:alert(1)', null],
    ['data:text/html,<script>', null],
    ['//example.com', null],
    [null, null],
  ])('allows only http(s) citation links: %s', (url, expected) => {
    expect(safeHttpUrl(url)).toBe(expected);
  });

  it('keeps a rated zero apart from a strength never rated', () => {
    expect(formatStrength(0)).toBe('0.00');
    expect(formatStrength(0.456)).toBe('0.46');
    expect(formatStrength(null)).toBeNull();
    expect(formatStrength(Number.NaN)).toBeNull();
  });
});

describe('rank history', () => {
  const ranked = (percentile, rank) => ({ eligible: true, percentile, rank, tied_count: 1 });
  const generation = (at, ranking, id = 'theme') => ({
    published_at: at,
    ranking_cohorts: { narrative_attention: { status: 'known', size: 17 } },
    observations: ranking === undefined ? [] : [{ economic_theme_id: id, rankings: { narrative_attention: ranking } }],
  });

  it('follows the canonical theme, breaks where it was absent or unranked, and says how it moved', () => {
    const history = rankHistory({
      canonical_economic_theme_id: 'theme',
      generations: [
        { ...generation('2026-12-08T01:00:00Z', ranked(50, 9)), observations: [
          { economic_theme_id: 'merged', rankings: { narrative_attention: ranked(1, 17) } },
          { economic_theme_id: 'theme', rankings: { narrative_attention: ranked(50, 9) } },
        ] },
        generation('2026-12-09T01:00:00Z', undefined),
        generation('2026-12-10T01:00:00Z', { eligible: false, reason: 'no_selected_support' }),
        generation('2026-12-11T01:00:00Z', ranked(94, 2)),
      ],
      gaps: [{ reason: 'history_unavailable' }],
    }, 'narrative_attention');

    expect(history).toEqual({
      points: [50, null, null, 94], publications: 4, since: '2026-12-08T01:00:00Z', hasGaps: false, trend: 'up 7 places',
    });
  });

  it('calls a flat line unchanged and inserts gap breaks without inflating publication count', () => {
    const flat = rankHistory({
      generations: [
        generation('2026-12-08T01:00:00Z', ranked(100, 1)),
        generation('2026-12-10T01:00:00Z', ranked(100, 1)),
      ],
      gaps: [{ start: '2026-12-09T01:00:00Z', end: '2026-12-10T01:00:00Z', reason: 'generation_not_captured' }],
    }, 'narrative_attention');
    expect(flat).toMatchObject({ points: [100, null, 100], publications: 2, trend: 'unchanged', hasGaps: true });
    expect(rankHistory({ generations: [generation('a', ranked(80, 3)), generation('b', ranked(70, 5))] }, 'narrative_attention').trend)
      .toBe('down 2 places');
    expect(rankHistory({ generations: [generation('a', ranked(80, 3))] }, 'narrative_attention').trend).toBeNull();
    expect(rankHistory(undefined, 'narrative_attention')).toEqual({
      points: [], publications: 0, since: null, hasGaps: false, trend: null,
    });
  });
});
