import { describe, expect, it } from 'vitest';
import {
  DEFAULT_QUERY,
  FILTERS_CLEARED,
  PAGE_SIZE,
  buildCatalogView,
  formatPublishedAt,
  nextCatalogQuery,
  parseCatalogQuery,
  presentRanking,
  serializeCatalogQuery,
} from './economicCatalogModel';

const VIEWS = [
  'broad_confirmation',
  'technical_attention',
  'fundamental_attention',
  'narrative_attention',
  'emerging',
];
const ranked = (percentile, rank = 1, tiedCount = 1) => ({
  eligible: true,
  reason: null,
  raw_value: percentile,
  percentile,
  rank,
  tied_count: tiedCount,
  rank_reason: null,
});
const ineligible = (reason) => ({
  eligible: false,
  reason,
  raw_value: null,
  percentile: null,
  rank: null,
  tied_count: null,
  rank_reason: 'not_eligible',
});
const unknown = {
  eligible: null,
  reason: 'not_computed',
  raw_value: null,
  percentile: null,
  rank: null,
  tied_count: null,
  rank_reason: 'eligibility_unknown',
};

function theme(id, name, { broad = unknown, ...overrides } = {}) {
  return {
    economic_theme_id: id,
    display_name: name,
    mechanism: `${name} mechanism`,
    lifecycle: 'active',
    aliases: [],
    facets: [],
    rankings: {
      ...Object.fromEntries(VIEWS.map((view) => [view, unknown])),
      broad_confirmation: broad,
    },
    evidence: {
      direct_observation_count: 4,
      derived_observation_count: 2,
      source_family_count: 3,
    },
    exposure: {
      security_count: 5,
      markets: ['US'],
      security_count_by_market: { US: 5 },
    },
    ...overrides,
  };
}

const catalog = (themes, cohortSize = 10) => ({
  generation_id: 'generation-1',
  published_at: '2026-12-12T14:30:00+00:00',
  generation: { authority_mode: 'economic' },
  ranking_cohorts: Object.fromEntries(
    VIEWS.map((view) => [view, { status: 'known', size: cohortSize }]),
  ),
  themes,
});

const query = (params = '') => parseCatalogQuery(new URLSearchParams(params));
const names = (view) => view.rows.map((row) => row.name);

describe('buildCatalogView sorting', () => {
  const themes = [
    theme('t5', 'Gamma', { broad: ineligible('requires_two_channels_and_two_direct_source_families') }),
    theme('t2', 'beta', { broad: ranked(90, 1, 2) }),
    theme('t4', 'delta'),
    theme('t1', 'Zero', { broad: ranked(0, 3) }),
    theme('t3', 'Alpha', { broad: ranked(90, 1, 2) }),
  ];

  it('defaults to broad confirmation descending, missing last, then name and ID', () => {
    expect(names(buildCatalogView(catalog(themes), query()))).toEqual([
      'Alpha', 'beta', 'Zero', 'delta', 'Gamma',
    ]);
  });

  it('keeps missing values last when the direction flips', () => {
    expect(names(buildCatalogView(catalog(themes), query('dir=asc')))).toEqual([
      'Zero', 'Alpha', 'beta', 'delta', 'Gamma',
    ]);
  });

  it('breaks a name tie by economic theme ID', () => {
    const view = buildCatalogView(
      catalog([theme('b', 'Same', { broad: ranked(50) }), theme('a', 'same', { broad: ranked(50) })]),
      query(),
    );
    expect(view.rows.map((row) => row.id)).toEqual(['a', 'b']);
  });

  it('sorts by name ascending by default and counts zero stocks as a value', () => {
    expect(names(buildCatalogView(catalog(themes), query('sort=display_name')))).toEqual([
      'Alpha', 'beta', 'delta', 'Gamma', 'Zero',
    ]);
    const counted = [
      theme('a', 'Unknown', { exposure: { security_count: null } }),
      theme('b', 'None', { exposure: { security_count: 0 } }),
      theme('c', 'Some', { exposure: { security_count: 2 } }),
    ];
    expect(names(buildCatalogView(catalog(counted), query('sort=security_count&dir=asc')))).toEqual([
      'None', 'Some', 'Unknown',
    ]);
  });
});

describe('presentRanking', () => {
  const cohort = { status: 'known', size: 14 };

  it('labels a tied rank with its tie size', () => {
    expect(presentRanking(ranked(87.5, 2, 3), cohort)).toMatchObject({
      state: 'ranked',
      label: '#2 (tied · 3)',
      percentile: '88 pct',
      cohort: 'of 14',
      sortValue: 87.5,
    });
    expect(presentRanking(ranked(60, 4), cohort).label).toBe('#4');
  });

  it('treats a zero percentile as a value, not as missing', () => {
    expect(presentRanking(ranked(0, 14), cohort)).toMatchObject({
      state: 'ranked',
      percentile: '0 pct',
      sortValue: 0,
    });
  });

  it('marks the only ranked theme in a singleton cohort', () => {
    const only = presentRanking(ranked(100), { status: 'known', size: 1 });
    expect(only.cohort).toBe('Only ranked theme');
    expect(only.detail).toMatch(/only theme ranked/i);
  });

  it('shows not applicable for an ineligible lifecycle', () => {
    expect(presentRanking(ineligible('lifecycle_not_emerging'), cohort)).toMatchObject({
      state: 'not_applicable',
      label: 'Not applicable',
      percentile: null,
      sortValue: null,
    });
  });

  it.each([
    'no_selected_support',
    'requires_two_channels_and_two_direct_source_families',
    'requires_two_families_on_two_dates',
  ])('shows limited evidence for unmet support (%s)', (reason) => {
    const shown = presentRanking(ineligible(reason), cohort);
    expect(shown).toMatchObject({ state: 'limited_evidence', label: 'Limited evidence' });
    expect(shown.detail).not.toBe('');
  });

  it('shows unavailable for unknown eligibility or an unverified cohort', () => {
    expect(presentRanking(unknown, cohort).label).toBe('Unavailable');
    expect(presentRanking(undefined, cohort).label).toBe('Unavailable');
    const unverified = presentRanking(
      { ...ranked(70), rank: null, tied_count: null, rank_reason: 'ranking_population_unverified' },
      { status: 'unknown', size: null },
    );
    expect(unverified).toMatchObject({ state: 'unavailable', label: 'Unavailable', sortValue: null });
    expect(unverified.detail).toMatch(/could not be verified/);
  });
});

describe('buildCatalogView filters', () => {
  const themes = [
    theme('t1', 'AI Memory', {
      broad: ranked(80, 2),
      aliases: ['HBM'],
      lifecycle: 'established',
      facets: [{ dimension: 'technology', value: 'hbm', display_value: 'HBM' }],
      exposure: {
        security_count: 3,
        markets: ['HK', 'US'],
        security_count_by_market: { HK: 1, US: 2 },
      },
    }),
    theme('t2', 'Copper Supply', {
      broad: ranked(95, 1),
      mechanism: 'Smelter outages tighten concentrate',
      facets: [{ dimension: 'commodity', value: 'copper', display_value: 'Copper' }],
    }),
  ];

  it('searches name, mechanism and aliases without case', () => {
    expect(names(buildCatalogView(catalog(themes), query('q=hbm')))).toEqual(['AI Memory']);
    expect(names(buildCatalogView(catalog(themes), query('q=SMELTER')))).toEqual(['Copper Supply']);
    expect(names(buildCatalogView(catalog(themes), query('q=ai+memory+')))).toEqual(['AI Memory']);
    expect(query('q=ai+').q).toBe('ai ');
  });

  it('filters by lifecycle and facet category from the catalog options', () => {
    const view = buildCatalogView(catalog(themes), query());
    expect(view.options.lifecycles).toEqual(['active', 'established']);
    expect(view.options.categories).toEqual([
      { value: 'commodity:copper', label: 'Commodity: Copper' },
      { value: 'technology:hbm', label: 'Technology: HBM' },
    ]);
    expect(names(buildCatalogView(catalog(themes), query('lifecycle=established')))).toEqual(['AI Memory']);
    expect(names(buildCatalogView(catalog(themes), query('category=commodity:copper')))).toEqual(['Copper Supply']);
  });

  it('narrows a market to its constituents while ranks stay global', () => {
    const global = buildCatalogView(catalog(themes), query());
    const hk = buildCatalogView(catalog(themes), query('market=HK'));

    expect(global.options.markets).toEqual(['HK', 'US']);
    expect(names(hk)).toEqual(['AI Memory']);
    expect(hk.rows[0].stockLabel).toBe('1 HK stock');
    expect(global.rows.find((row) => row.id === 't1').stockLabel).toBe('3 stocks');
    expect(hk.rows[0].rankings.broad_confirmation).toEqual(
      global.rows.find((row) => row.id === 't1').rankings.broad_confirmation,
    );
  });

  it('ignores filter values the catalog does not offer', () => {
    const view = buildCatalogView(catalog(themes), query('market=JP&lifecycle=bogus&category=x:y'));
    expect(view.rows).toHaveLength(2);
    expect(view.query).toMatchObject({ market: '', lifecycle: '', category: '' });
    expect(view.filtered).toBe(false);
  });

  it('reports a filtered empty result and clears back to every theme', () => {
    const empty = buildCatalogView(catalog(themes), query('q=nothing&sort=display_name'));
    expect(empty).toMatchObject({ total: 0, filtered: true });
    const cleared = nextCatalogQuery(empty.query, FILTERS_CLEARED);
    expect(cleared).toMatchObject({ q: '', sort: 'display_name', page: 1 });
    expect(buildCatalogView(catalog(themes), cleared).total).toBe(2);
  });

  it('formats evidence breadth with zero counts', () => {
    const [row] = buildCatalogView(catalog([theme('t1', 'Fresh', {
      evidence: { direct_observation_count: 0, derived_observation_count: 0, source_family_count: 0 },
    })]), query()).rows;
    expect(row.evidenceLabel).toBe('0 direct · 0 derived');
    expect(row.sourceFamilyLabel).toBe('0 source families');
  });
});

describe('buildCatalogView pages', () => {
  const many = Array.from({ length: PAGE_SIZE + 5 }, (_, index) => (
    theme(`t${String(index).padStart(2, '0')}`, `Theme ${String(index).padStart(2, '0')}`)
  ));

  it('slices a page and clamps one past the end', () => {
    expect(buildCatalogView(catalog(many), query('page=2'))).toMatchObject({
      page: 2, pageCount: 2, total: PAGE_SIZE + 5,
    });
    expect(buildCatalogView(catalog(many), query('page=2')).rows).toHaveLength(5);
    expect(buildCatalogView(catalog(many), query('page=99')).page).toBe(2);
  });
});

describe('catalog URL query', () => {
  it('round-trips through search params and omits defaults', () => {
    const state = {
      q: 'memory', lifecycle: 'active', category: 'technology:hbm', market: 'HK',
      sort: 'display_name', dir: 'desc', page: 3, view: 'cards',
    };
    expect(parseCatalogQuery(serializeCatalogQuery(state))).toEqual(state);
    expect(serializeCatalogQuery(DEFAULT_QUERY).toString()).toBe('');
    expect(serializeCatalogQuery({ ...DEFAULT_QUERY, sort: 'display_name', dir: 'asc' }).toString())
      .toBe('sort=display_name');
  });

  it('falls back to defaults for invalid params', () => {
    expect(query('sort=bogus&dir=sideways&page=-2&view=grid')).toEqual(DEFAULT_QUERY);
    expect(query('page=1.5').page).toBe(1);
    expect(query('sort=display_name').dir).toBe('asc');
  });

  it('resets the page on a filter or sort change and the direction on a new sort', () => {
    const current = { ...DEFAULT_QUERY, page: 4 };
    expect(nextCatalogQuery(current, { q: 'ai' })).toMatchObject({ q: 'ai', page: 1 });
    expect(nextCatalogQuery(current, { view: 'cards' })).toMatchObject({ view: 'cards', page: 4 });
    expect(nextCatalogQuery(current, { sort: 'display_name' })).toMatchObject({ dir: 'asc', page: 1 });
    expect(nextCatalogQuery(current, { sort: 'display_name', dir: 'desc' }).dir).toBe('desc');
  });
});

describe('formatPublishedAt', () => {
  it('formats a UTC publication time and names a missing one', () => {
    expect(formatPublishedAt('2026-12-12T14:30:00+00:00')).toBe('Dec 12, 2026, 14:30 UTC');
    expect(formatPublishedAt(null)).toBeNull();
    expect(formatPublishedAt('not a date')).toBeNull();
  });
});
