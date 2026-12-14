import { describe, expect, it } from 'vitest';
import {
  DEFAULT_QUERY,
  FILTERS_CLEARED,
  PAGE_SIZE,
  biggestMovers,
  buildCatalogView,
  channelDots,
  emptyLensReasons,
  formatPublishedAt,
  formatShortDate,
  isNewTheme,
  leadLens,
  lensCounts,
  nextCatalogQuery,
  parseCatalogQuery,
  presentRanking,
  serializeCatalogQuery,
  trendingOrder,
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

function theme(id, name, { rankings = {}, ...overrides } = {}) {
  return {
    economic_theme_id: id,
    display_name: name,
    mechanism: `${name} mechanism`,
    lifecycle: 'provisional',
    aliases: [],
    facets: [],
    rankings: { ...Object.fromEntries(VIEWS.map((view) => [view, unknown])), ...rankings },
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
    VIEWS.map((view) => [view, { status: 'known', size: cohortSize, ineligible_reasons: {} }]),
  ),
  themes,
});

const query = (params = '') => parseCatalogQuery(new URLSearchParams(params));
const names = (rows) => rows.map((row) => row.name);
const rowsOf = (themes) => buildCatalogView(catalog(themes), query()).rows;

describe('presentRanking', () => {
  const cohort = { status: 'known', size: 14 };

  it('ranks only an eligible theme with a verified position, keeping ties and the cohort size', () => {
    expect(presentRanking(ranked(87.5, 2, 3), cohort)).toEqual({
      ranked: true, rank: 2, tiedCount: 3, percentile: 87.5, size: 14,
    });
    expect(presentRanking(ranked(60, 4), cohort).tiedCount).toBe(1);
  });

  it('keeps a zero percentile as a rank, not as missing', () => {
    expect(presentRanking(ranked(0, 14), cohort)).toMatchObject({ ranked: true, rank: 14, percentile: 0 });
  });

  it('never ranks an ineligible, unknown or unverified theme, and keeps why', () => {
    expect(presentRanking(ineligible('lifecycle_not_emerging'), cohort))
      .toEqual({ ranked: false, reason: 'lifecycle_not_emerging' });
    expect(presentRanking(unknown, cohort)).toEqual({ ranked: false, reason: 'not_computed' });
    expect(presentRanking(undefined, cohort)).toEqual({ ranked: false, reason: 'not_published' });
    expect(presentRanking(
      { ...ranked(70), rank: null, tied_count: null, rank_reason: 'ranking_population_unverified' },
      { status: 'unknown', size: null },
    )).toEqual({ ranked: false, reason: 'ranking_population_unverified' });
  });
});

describe('trending', () => {
  const themes = [
    theme('early', 'Early'),
    theme('news-low', 'News Low', { rankings: { narrative_attention: ranked(40, 3) } }),
    theme('news-high', 'News High', { rankings: { narrative_attention: ranked(90, 1) } }),
    theme('two-channels', 'Two Channels', {
      rankings: { narrative_attention: ranked(10, 4), technical_attention: ranked(20, 2) },
    }),
    theme('confirmed-2', 'Confirmed Two', {
      rankings: { broad_confirmation: ranked(50, 2), narrative_attention: ranked(5, 5) },
    }),
    theme('confirmed-1', 'Confirmed One', {
      rankings: { broad_confirmation: ranked(100, 1), narrative_attention: ranked(1, 6) },
    }),
    theme('emerging-only', 'Emerging Only', { rankings: { emerging: ranked(99, 1) } }),
    theme('b-tie', 'beta', { rankings: { narrative_attention: ranked(40, 3, 2) } }),
  ];

  it('orders Confirmed first, then more ranked channels, then the lead percentile, then name', () => {
    expect(names(trendingOrder(rowsOf(themes)))).toEqual([
      'Confirmed One', 'Confirmed Two', 'Two Channels', 'News High', 'beta', 'News Low', 'Emerging Only',
    ]);
  });

  it('leads with Confirmed, then the strongest channel, then Emerging', () => {
    const rows = Object.fromEntries(rowsOf(themes).map((row) => [row.id, row]));
    expect(leadLens(rows['confirmed-2'])).toMatchObject({ key: 'broad_confirmation', ranking: { rank: 2 } });
    expect(leadLens(rows['two-channels'])).toMatchObject({ key: 'technical_attention', ranking: { percentile: 20 } });
    expect(leadLens(rows['emerging-only'])).toMatchObject({ key: 'emerging' });
    expect(leadLens(rows.early)).toBeNull();
  });

  it('counts each lens, trending and every mention', () => {
    expect(lensCounts(rowsOf(themes))).toEqual({
      trending: 7,
      all: 8,
      broad_confirmation: 2,
      narrative_attention: 6,
      fundamental_attention: 0,
      technical_attention: 1,
      emerging: 1,
    });
  });

  it('lights a channel dot only where the theme is ranked, scaled by percentile', () => {
    const [row] = rowsOf([theme('t', 'T', {
      rankings: { narrative_attention: ranked(100, 1), fundamental_attention: ranked(0, 9) },
      channel_activity: { narrative_attention: 2, fundamental_attention: null, technical_attention: 0 },
    })]);
    expect(channelDots(row)).toEqual([
      { key: 'narrative_attention', letter: 'N', ranked: true, opacity: 1, title: 'News flow: #1 of 10 · 100 pct · active on 2 days' },
      { key: 'fundamental_attention', letter: 'F', ranked: true, opacity: 0.4, title: 'Fundamentals: #9 of 10 · 0 pct' },
      { key: 'technical_attention', letter: 'T', ranked: false, opacity: 0, title: 'Technicals: not ranked · active on 0 days' },
    ]);
  });
});

describe('emptyLensReasons', () => {
  it('explains a lens once with the cohort counts, largest group first', () => {
    expect(emptyLensReasons({
      status: 'known',
      size: 0,
      ineligible_reasons: {
        no_selected_support: 17,
        requires_two_channels_and_two_direct_source_families: 94,
        unspecified: 0,
      },
    })).toEqual([
      { reason: 'requires_two_channels_and_two_direct_source_families', count: 94, text: 'fewer than 2 signal types or 2 first-hand sources' },
      { reason: 'no_selected_support', count: 17, text: 'no evidence in the scoring window' },
    ]);
  });

  it('has nothing to count for an unverified or missing cohort', () => {
    expect(emptyLensReasons({ status: 'unknown', size: null, ineligible_reasons: null })).toEqual([]);
    expect(emptyLensReasons(undefined)).toEqual([]);
  });
});

describe('lens views', () => {
  const themes = [
    theme('a', 'Alpha', { rankings: { narrative_attention: ranked(50, 2, 2) } }),
    theme('b', 'Bravo', { rankings: { narrative_attention: ranked(50, 2, 2) } }),
    theme('c', 'Charlie', { rankings: { narrative_attention: ranked(100, 1) } }),
    theme('d', 'Delta', { exposure: { security_count: 0, markets: [], security_count_by_market: {} } }),
    theme('e', 'echo'),
  ];

  it('lists the trending themes and leaves the rest as early mentions', () => {
    const view = buildCatalogView(catalog(themes), query());
    expect(view.query.lens).toBe('trending');
    expect(names(view.list)).toEqual(['Charlie', 'Alpha', 'Bravo']);
    expect(names(view.early)).toEqual(['Delta', 'echo']);
    expect(view.early[0].stockLabel).toBe('No listed stocks');
  });

  it('lists a lens by rank and has no early mentions', () => {
    const view = buildCatalogView(catalog(themes), query('lens=narrative_attention'));
    expect(names(view.list)).toEqual(['Charlie', 'Alpha', 'Bravo']);
    expect(view.early).toEqual([]);
    expect(buildCatalogView(catalog(themes), query('lens=technical_attention')).list).toEqual([]);
  });

  it('puts ranked themes first in All mentions, then sorts by a column and pages', () => {
    expect(names(buildCatalogView(catalog(themes), query('lens=all')).list))
      .toEqual(['Charlie', 'Alpha', 'Bravo', 'Delta', 'echo']);
    expect(names(buildCatalogView(catalog(themes), query('lens=all&dir=desc')).list))
      .toEqual(['Bravo', 'Alpha', 'Charlie', 'Delta', 'echo']);
    expect(names(buildCatalogView(catalog(themes), query('lens=all&sort=security_count&dir=asc')).list))
      .toEqual(['Delta', 'Alpha', 'Bravo', 'Charlie', 'echo']);

    const many = Array.from({ length: PAGE_SIZE + 5 }, (_, index) => theme(`t${index}`, `Theme ${String(index).padStart(2, '0')}`));
    expect(buildCatalogView(catalog(many), query('lens=all&page=2'))).toMatchObject({ page: 2, pageCount: 2, total: PAGE_SIZE + 5 });
    expect(buildCatalogView(catalog(many), query('lens=all&page=99')).page).toBe(2);
  });
});

describe('filters', () => {
  const themes = [
    theme('t1', 'AI Memory', {
      rankings: { narrative_attention: ranked(80, 2) },
      aliases: ['HBM'],
      lifecycle: 'established',
      facets: [{ dimension: 'technology', value: 'hbm', display_value: 'HBM' }],
      exposure: { security_count: 3, markets: ['HK', 'US'], security_count_by_market: { HK: 1, US: 2 } },
    }),
    theme('t2', 'Copper Supply', {
      rankings: { narrative_attention: ranked(95, 1) },
      mechanism: 'Smelter outages tighten concentrate',
      facets: [{ dimension: 'commodity', value: 'copper', display_value: 'Copper' }],
      top_symbols: [{ symbol: 'FCX', market: 'US', exposure_strength: 0.9, directness: 'direct' }],
    }),
  ];

  it('searches name, mechanism, aliases and tickers without case', () => {
    expect(names(buildCatalogView(catalog(themes), query('q=hbm')).list)).toEqual(['AI Memory']);
    expect(names(buildCatalogView(catalog(themes), query('q=SMELTER')).list)).toEqual(['Copper Supply']);
    expect(names(buildCatalogView(catalog(themes), query('q=fcx')).list)).toEqual(['Copper Supply']);
    expect(names(buildCatalogView(catalog(themes), query('q=ai+memory+')).list)).toEqual(['AI Memory']);
    expect(query('q=ai+').q).toBe('ai ');
  });

  it('filters by lifecycle and facet category from the catalog options', () => {
    const view = buildCatalogView(catalog(themes), query());
    expect(view.options.lifecycles).toEqual(['established', 'provisional']);
    expect(view.options.categories).toEqual([
      { value: 'commodity:copper', label: 'Commodity: Copper' },
      { value: 'technology:hbm', label: 'Technology: HBM' },
    ]);
    expect(names(buildCatalogView(catalog(themes), query('lifecycle=established')).list)).toEqual(['AI Memory']);
    expect(names(buildCatalogView(catalog(themes), query('category=commodity:copper')).list)).toEqual(['Copper Supply']);
  });

  it('narrows a market to its constituents while ranks and counts stay global', () => {
    const global = buildCatalogView(catalog(themes), query());
    const hk = buildCatalogView(catalog(themes), query('market=HK'));

    expect(global.options.markets).toEqual(['HK', 'US']);
    expect(names(hk.list)).toEqual(['AI Memory']);
    expect(hk.list[0].stockLabel).toBe('1 HK stock');
    expect(global.rows.find((row) => row.id === 't1').stockLabel).toBe('3 stocks');
    expect(hk.counts).toEqual(global.counts);
  });

  it('ignores filter values the catalog does not offer', () => {
    const view = buildCatalogView(catalog(themes), query('market=JP&lifecycle=bogus&category=x:y'));
    expect(view.list).toHaveLength(2);
    expect(view.query).toMatchObject({ market: '', lifecycle: '', category: '' });
    expect(view.filtered).toBe(false);
  });

  it('reports a filtered empty result and clears back to every theme', () => {
    const empty = buildCatalogView(catalog(themes), query('q=nothing&lens=all&sort=display_name'));
    expect(empty).toMatchObject({ total: 0, filtered: true });
    const cleared = nextCatalogQuery(empty.query, FILTERS_CLEARED);
    expect(cleared).toMatchObject({ q: '', lens: 'all', sort: 'display_name', page: 1 });
    expect(buildCatalogView(catalog(themes), cleared).total).toBe(2);
  });
});

describe('phase 2 fields', () => {
  const published = '2026-12-14T01:26:08+00:00';

  it('reads tickers, a price summary for the shown market and rank moves when published', () => {
    const [row] = buildCatalogView(catalog([theme('t', 'Inference', {
      rankings: { narrative_attention: ranked(100, 1) },
      top_symbols: [{ symbol: 'CBRS' }, { symbol: 'NVDA' }, { symbol: null }],
      market_summary: {
        market: 'US', benchmark_symbol: 'SPY', single_stock: false, rel_return_5d: 0, rel_return_21d: -4, reason: null,
      },
      rank_change: { narrative_attention: { previous_rank: 4, delta: 3, previous_published_at: '2026-12-07T00:00:00Z' } },
    })]), query()).rows;

    expect(row.tickers).toEqual(['CBRS', 'NVDA']);
    expect(row.price).toEqual({ market: 'US', benchmark: 'SPY', rel5: 0, rel21: -4, singleStock: false, reason: null });
    expect(biggestMovers([row]).up.map(({ delta }) => delta)).toEqual([3]);
  });

  it('degrades to phase 1 when the fields are absent or null', () => {
    const view = buildCatalogView(catalog([theme('t', 'Inference', {
      rankings: { narrative_attention: ranked(100, 1) },
      market_summary: null,
      rank_change: null,
    })]), query());
    expect(view.rows[0]).toMatchObject({ tickers: [], price: null, rankChange: null, isNew: false });
    expect(view.hasPrices).toBe(false);
    expect(view.movers).toEqual({ up: [], down: [] });
  });

  it('hides a price summary for a market other than the one shown', () => {
    const summary = { market: 'US', benchmark_symbol: 'SPY', rel_return_21d: 1 };
    const themes = [theme('t', 'T', {
      market_summary: summary,
      exposure: { security_count: 2, markets: ['HK', 'US'], security_count_by_market: { HK: 1, US: 1 } },
    })];
    expect(buildCatalogView(catalog(themes), query('market=US')).hasPrices).toBe(true);
    expect(buildCatalogView(catalog(themes), query('market=HK')).hasPrices).toBe(false);
  });

  it('picks the biggest lead-lens moves and never counts an unknown move', () => {
    const move = (delta) => ({ narrative_attention: { previous_rank: 5, delta } });
    const rows = rowsOf([
      theme('a', 'A', { rankings: { narrative_attention: ranked(90, 1) }, rank_change: move(2) }),
      theme('b', 'B', { rankings: { narrative_attention: ranked(80, 2) }, rank_change: move(5) }),
      theme('c', 'C', { rankings: { narrative_attention: ranked(70, 3) }, rank_change: move(-1) }),
      theme('d', 'D', { rankings: { narrative_attention: ranked(60, 4) }, rank_change: move(0) }),
      theme('e', 'E', { rankings: { narrative_attention: ranked(50, 5) }, rank_change: null }),
      theme('f', 'F', { rank_change: move(9) }),
    ]);
    const movers = biggestMovers(rows);
    expect(movers.up.map(({ row, delta }) => [row.name, delta])).toEqual([['B', 5], ['A', 2]]);
    expect(movers.down.map(({ row, delta }) => [row.name, delta])).toEqual([['C', -1]]);
  });

  it('marks a theme new for its first 7 days', () => {
    expect(isNewTheme({ first_seen_at: '2026-12-08T01:26:09Z' }, published)).toBe(true);
    expect(isNewTheme({ first_seen_at: '2026-12-07T01:26:08Z' }, published)).toBe(false);
    expect(isNewTheme({ first_seen_at: null }, published)).toBe(false);
    expect(isNewTheme({ first_seen_at: '2026-12-15T00:00:00Z' }, published)).toBe(false);
  });
});

describe('catalog URL query', () => {
  it('round-trips through search params and omits defaults', () => {
    const state = {
      q: 'memory', lifecycle: 'established', category: 'technology:hbm', market: 'HK',
      lens: 'all', sort: 'display_name', dir: 'desc', page: 3,
    };
    expect(parseCatalogQuery(serializeCatalogQuery(state))).toEqual(state);
    expect(serializeCatalogQuery(DEFAULT_QUERY).toString()).toBe('');
    expect(serializeCatalogQuery({ ...DEFAULT_QUERY, lens: 'all', sort: 'display_name', dir: 'asc' }).toString())
      .toBe('lens=all&sort=display_name');
  });

  it('maps a legacy metric sort to its lens and a legacy column sort to All mentions', () => {
    expect(query('sort=narrative_attention&dir=desc')).toMatchObject({ lens: 'narrative_attention', sort: 'lead' });
    expect(query('sort=broad_confirmation')).toMatchObject({ lens: 'broad_confirmation' });
    expect(query('sort=display_name&dir=desc')).toMatchObject({ lens: 'all', sort: 'display_name', dir: 'desc' });
    expect(query('sort=security_count')).toMatchObject({ lens: 'all', sort: 'security_count', dir: 'desc' });
    expect(query('lens=emerging&sort=display_name')).toMatchObject({ lens: 'emerging', sort: 'lead' });
    expect(parseCatalogQuery(serializeCatalogQuery(nextCatalogQuery(query('lens=trending&sort=display_name'), { q: 'ai' }))))
      .toMatchObject({ lens: 'trending', q: 'ai', sort: 'lead' });
  });

  it('falls back to defaults for invalid params and drops the old layout param', () => {
    expect(query('lens=bogus&sort=bogus&dir=sideways&page=-2&view=cards')).toEqual(DEFAULT_QUERY);
    expect(query('page=1.5').page).toBe(1);
  });

  it('resets the page on any change and the table order on a new lens', () => {
    const current = { ...DEFAULT_QUERY, lens: 'all', sort: 'display_name', page: 4 };
    expect(nextCatalogQuery(current, { q: 'ai' })).toMatchObject({ q: 'ai', page: 1, sort: 'display_name' });
    expect(nextCatalogQuery(current, { page: 2 }).page).toBe(2);
    expect(nextCatalogQuery(current, { lens: 'trending' })).toMatchObject({ lens: 'trending', sort: 'lead', dir: 'asc' });
    expect(nextCatalogQuery(current, { sort: 'security_count' })).toMatchObject({ dir: 'desc', page: 1 });
    expect(nextCatalogQuery(current, { sort: 'security_count', dir: 'asc' }).dir).toBe('asc');
  });
});

describe('dates', () => {
  it('formats a UTC publication time and names a missing one', () => {
    expect(formatPublishedAt('2026-12-12T14:30:00+00:00')).toBe('Dec 12, 2026, 14:30 UTC');
    expect(formatPublishedAt(null)).toBeNull();
    expect(formatPublishedAt('not a date')).toBeNull();
    expect(formatShortDate('2026-12-08T23:30:00Z')).toBe('Dec 8');
    expect(formatShortDate(undefined)).toBeNull();
  });
});
