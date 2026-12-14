export const PAGE_SIZE = 25;
export const PREVIEW_ROWS = 7;
const NEW_THEME_DAYS = 7;
const DAY_MS = 24 * 60 * 60 * 1000;

export const METRICS = [
  {
    key: 'broad_confirmation',
    label: 'Confirmed',
    short: 'Confirmed',
    description: 'Two or more signal types agree, backed by two independent first-hand sources. '
      + 'Scored as the average of their percentiles.',
  },
  {
    key: 'narrative_attention',
    label: 'News flow',
    short: 'News',
    letter: 'N',
    description: 'News and commentary, social posts included, over 14 days, weighted toward the last 3.',
  },
  {
    key: 'fundamental_attention',
    label: 'Fundamentals',
    short: 'Fund.',
    letter: 'F',
    description: 'Earnings, guidance and filings over 90 days, weighted toward the last 30.',
  },
  {
    key: 'technical_attention',
    label: 'Technicals',
    short: 'Tech.',
    letter: 'T',
    description: 'Recent technical signals on the theme’s stocks.',
  },
  {
    key: 'emerging',
    label: 'Emerging',
    short: 'Emerging',
    description: 'New independent sources this week against the prior three weeks. '
      + 'Provisional and reactivated themes only.',
  },
];
export const CHANNELS = METRICS.filter((metric) => metric.letter);
export const TRENDING_RULE = 'Confirmed themes first, then themes ranked by more signal types, then the strongest '
  + 'single-lens percentile, then name. Trending is an ordering, not a score: each row shows the lens rank it comes from.';
export const LENSES = [
  { key: 'trending', label: 'Trending', description: TRENDING_RULE },
  ...METRICS,
  { key: 'all', label: 'All mentions', description: 'Every theme in this publication, ranked themes first.' },
];
export const lensOf = (key) => LENSES.find((lens) => lens.key === key);

export const TABLE_SORTS = {
  lead: { label: 'Lead rank', dir: 'asc', value: (row, position) => position.get(row.id) ?? null },
  display_name: { label: 'Theme', dir: 'asc', value: (row) => row.name },
  security_count: { label: 'Stocks', dir: 'desc', value: (row) => row.stockCount },
  evidence_breadth: { label: 'Sources', dir: 'desc', value: (row) => row.sourceFamilies },
  rel_return_21d: { label: '21d vs benchmark', dir: 'desc', value: (row) => row.price?.rel21 ?? null },
};

export const FILTERS_CLEARED = { q: '', lifecycle: '', category: '', market: '' };
export const DEFAULT_QUERY = {
  ...FILTERS_CLEARED,
  lens: 'trending',
  sort: 'lead',
  dir: 'asc',
  page: 1,
};

const REASON_TEXT = {
  requires_two_channels_and_two_direct_source_families: 'fewer than 2 signal types or 2 first-hand sources',
  no_selected_support: 'no evidence in the scoring window',
  requires_two_families_on_two_dates: 'fewer than 2 sources on 2 different dates this week',
  lifecycle_not_emerging: 'established themes are not scored',
  not_computed: 'not computed for this publication',
  not_published: 'not published for this theme',
  ranking_population_unverified: 'the ranked group could not be verified',
  unspecified: 'no reason recorded',
};
export const rankingReasonText = (code) => REASON_TEXT[code] ?? code.replaceAll('_', ' ');

const finite = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null);
export const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const collator = new Intl.Collator(undefined, { sensitivity: 'base' });
const byName = (a, b) => collator.compare(a.name ?? '', b.name ?? '') || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);

export function parseCatalogQuery(searchParams) {
  const text = (key) => searchParams.get(key)?.trim() ?? '';
  const legacySort = text('sort');
  let lens = DEFAULT_QUERY.lens;
  if (lensOf(text('lens'))) lens = text('lens');
  else if (METRICS.some(({ key }) => key === legacySort)) lens = legacySort;
  else if (Object.hasOwn(TABLE_SORTS, legacySort)) lens = 'all';
  const sort = lens === 'all' && Object.hasOwn(TABLE_SORTS, legacySort) ? legacySort : DEFAULT_QUERY.sort;
  const page = Number(text('page'));
  return {
    q: searchParams.get('q') ?? '',
    lifecycle: text('lifecycle'),
    category: text('category'),
    market: text('market'),
    lens,
    sort,
    dir: lens === 'all' && ['asc', 'desc'].includes(text('dir')) ? text('dir') : TABLE_SORTS[sort].dir,
    page: Number.isInteger(page) && page > 0 ? page : 1,
  };
}

export function serializeCatalogQuery(query) {
  const defaults = { ...DEFAULT_QUERY, dir: TABLE_SORTS[query.sort].dir };
  return new URLSearchParams(
    Object.entries(query)
      .filter(([key, value]) => key in defaults && value !== defaults[key])
      .map(([key, value]) => [key, String(value)]),
  );
}

export function nextCatalogQuery(query, patch) {
  const next = { ...query, ...patch };
  if (patch.lens && patch.lens !== query.lens) {
    Object.assign(next, { sort: DEFAULT_QUERY.sort, dir: DEFAULT_QUERY.dir });
  }
  if (patch.sort && patch.sort !== query.sort && !patch.dir) next.dir = TABLE_SORTS[patch.sort].dir;
  if (!('page' in patch)) next.page = 1;
  return next;
}

/** A rank only where the API returned an eligible theme with a verified cohort position. */
export function presentRanking(ranking, cohort) {
  const percentile = finite(ranking?.percentile);
  const rank = finite(ranking?.rank);
  if (ranking?.eligible === true && rank !== null && percentile !== null) {
    return {
      ranked: true,
      rank,
      tiedCount: Math.max(1, finite(ranking.tied_count) ?? 1),
      percentile,
      size: finite(cohort?.size),
    };
  }
  return {
    ranked: false,
    reason: (ranking?.eligible === true ? ranking.rank_reason : ranking?.reason) || 'not_published',
  };
}

export const rankingsOf = (theme, cohorts) => Object.fromEntries(METRICS.map(({ key }) => [
  key,
  presentRanking(theme.rankings?.[key], cohorts?.[key]),
]));

export function signalScorecard(rankings) {
  const groups = new Map();
  for (const { key, label } of METRICS) {
    if (!rankings[key].ranked) groups.set(rankings[key].reason, [...(groups.get(rankings[key].reason) ?? []), label]);
  }
  return {
    ranked: METRICS.filter(({ key }) => rankings[key].ranked).map((metric) => ({ metric, ranking: rankings[metric.key] })),
    unranked: [...groups].map(([reason, labels]) => ({ reason, labels, text: rankingReasonText(reason) })),
  };
}

export const formatRank = ({ rank, size, tiedCount }) => (
  `#${rank}${size ? ` of ${size}` : ''}${tiedCount > 1 ? ` · tie ×${tiedCount}` : ''}`
);

export function leadLens(row) {
  const { rankings } = row;
  if (rankings.broad_confirmation.ranked) {
    return { key: 'broad_confirmation', ranking: rankings.broad_confirmation };
  }
  let lead = null;
  for (const { key } of CHANNELS) {
    if (rankings[key].ranked && (!lead || rankings[key].percentile > lead.ranking.percentile)) {
      lead = { key, ranking: rankings[key] };
    }
  }
  if (lead) return lead;
  return rankings.emerging.ranked ? { key: 'emerging', ranking: rankings.emerging } : null;
}

const channelCount = (row) => CHANNELS.filter(({ key }) => row.rankings[key].ranked).length;
const confirmedRank = (row) => (
  row.rankings.broad_confirmation.ranked ? row.rankings.broad_confirmation.rank : Number.MAX_SAFE_INTEGER
);

/** Ranked themes only: Confirmed rank, then ranked N/F/T count, then lead percentile, then name. */
export function trendingOrder(rows) {
  return rows
    .filter((row) => row.ranked)
    .sort((a, b) => (
      confirmedRank(a) - confirmedRank(b)
      || channelCount(b) - channelCount(a)
      || leadLens(b).ranking.percentile - leadLens(a).ranking.percentile
      || byName(a, b)
    ));
}

export function lensCounts(rows) {
  return {
    trending: rows.filter((row) => row.ranked).length,
    all: rows.length,
    ...Object.fromEntries(METRICS.map(({ key }) => [key, rows.filter((row) => row.rankings[key].ranked).length])),
  };
}

export function channelDots(row) {
  return CHANNELS.map(({ key, letter, label }) => {
    const ranking = row.rankings[key];
    const active = finite(row.channelActivity?.[key]);
    const activity = active === null ? null : `active on ${plural(active, 'day')}`;
    if (!ranking.ranked) {
      return { key, letter, ranked: false, opacity: 0, title: [`${label}: not ranked`, activity].filter(Boolean).join(' · ') };
    }
    const percentile = Math.min(100, Math.max(0, ranking.percentile));
    return {
      key,
      letter,
      ranked: true,
      opacity: 0.4 + (percentile / 100) * 0.6,
      title: [
        `${label}: #${ranking.rank}${ranking.size ? ` of ${ranking.size}` : ''} · ${Math.round(percentile)} pct`,
        activity,
      ].filter(Boolean).join(' · '),
    };
  });
}

export function emptyLensReasons(cohort) {
  return Object.entries(cohort?.ineligible_reasons ?? {})
    .filter(([, count]) => count > 0)
    .map(([reason, count]) => ({ reason, count, text: rankingReasonText(reason) }))
    .sort((a, b) => b.count - a.count || a.reason.localeCompare(b.reason));
}

/** Places moved in a lens since the comparison publication; null when unknown (e.g. a history gap). */
export const rankMove = (row, lensKey) => finite(row.rankChange?.[lensKey]?.delta);

export function biggestMovers(rows) {
  const moved = rows
    .map((row) => {
      const lead = leadLens(row);
      return { row, delta: lead ? rankMove(row, lead.key) : null };
    })
    .filter(({ delta }) => delta);
  return {
    up: moved.filter(({ delta }) => delta > 0).sort((a, b) => b.delta - a.delta || byName(a.row, b.row)).slice(0, 4),
    down: moved.filter(({ delta }) => delta < 0).sort((a, b) => a.delta - b.delta || byName(a.row, b.row)).slice(0, 2),
  };
}

export function isNewTheme(theme, publishedAt) {
  const age = Date.parse(publishedAt ?? '') - Date.parse(theme?.first_seen_at ?? '');
  return age >= 0 && age < NEW_THEME_DAYS * DAY_MS;
}

const facetKey = (facet) => `${facet.dimension}:${facet.value}`;

function catalogOptions(themes) {
  const lifecycles = new Set();
  const markets = new Set();
  const categories = new Map();
  for (const theme of themes) {
    if (theme.lifecycle) lifecycles.add(theme.lifecycle);
    for (const market of theme.exposure?.markets ?? []) markets.add(market);
    for (const facet of theme.facets ?? []) {
      const dimensionLabel = capitalize(facet.dimension).replaceAll('_', ' ');
      categories.set(facetKey(facet), `${dimensionLabel}: ${facet.display_value || facet.value}`);
    }
  }
  return {
    lifecycles: [...lifecycles].sort(),
    markets: [...markets].sort(),
    categories: [...categories]
      .map(([value, label]) => ({ value, label }))
      .sort((left, right) => collator.compare(left.label, right.label)),
  };
}

function priceOf(summary, market) {
  if (!summary || (market && summary.market !== market)) return null;
  return {
    market: summary.market,
    benchmark: summary.benchmark_symbol,
    rel5: finite(summary.rel_return_5d),
    rel21: finite(summary.rel_return_21d),
    singleStock: summary.single_stock === true,
    reason: summary.reason ?? null,
  };
}

function toRow(theme, cohorts, market, publishedAt) {
  const exposure = theme.exposure ?? {};
  const stockCount = finite(market ? exposure.security_count_by_market?.[market] : exposure.security_count);
  const sourceFamilies = finite(theme.evidence?.source_family_count);
  const tickers = (theme.top_symbols ?? []).map((row) => row?.symbol).filter(Boolean);
  const rankings = rankingsOf(theme, cohorts);
  let stockLabel = plural(stockCount, market ? `${market} stock` : 'stock');
  if (stockCount === null) stockLabel = 'Stocks unavailable';
  else if (stockCount === 0) stockLabel = 'No listed stocks';
  return {
    id: theme.economic_theme_id,
    name: theme.display_name || null,
    mechanism: theme.mechanism || null,
    lifecycle: theme.lifecycle || null,
    rankings,
    ranked: METRICS.some(({ key }) => rankings[key].ranked),
    tickers,
    stockCount,
    stockLabel,
    sourceFamilies,
    sourceLabel: sourceFamilies === null ? 'Sources unavailable' : plural(sourceFamilies, 'source'),
    price: priceOf(theme.market_summary, market),
    rankChange: theme.rank_change ?? null,
    channelActivity: theme.channel_activity ?? null,
    isNew: isNewTheme(theme, publishedAt),
    haystack: [theme.display_name, theme.mechanism, ...(theme.aliases ?? []), ...tickers]
      .filter(Boolean)
      .map((text) => text.toLowerCase()),
    facets: (theme.facets ?? []).map(facetKey),
    marketCounts: exposure.security_count_by_market ?? {},
  };
}

function compareRows(sort, dir, position) {
  const { value } = TABLE_SORTS[sort];
  const sign = dir === 'asc' ? 1 : -1;
  return (a, b) => {
    const left = value(a, position);
    const right = value(b, position);
    const nullsLast = (left === null) - (right === null);
    if (nullsLast) return nullsLast;
    if (left !== null) {
      const order = typeof left === 'string' ? collator.compare(left, right) : left - right;
      if (order) return sign * order;
    }
    return byName(a, b);
  };
}

export function buildCatalogView(catalog, requested) {
  const themes = catalog?.themes ?? [];
  const options = catalogOptions(themes);
  const offered = (value, values) => (values.includes(value) ? value : '');
  const query = {
    ...requested,
    lifecycle: offered(requested.lifecycle, options.lifecycles),
    market: offered(requested.market, options.markets),
    category: offered(requested.category, options.categories.map((option) => option.value)),
  };
  const rows = themes.map((theme) => toRow(theme, catalog?.ranking_cohorts, query.market, catalog?.published_at));
  const trending = trendingOrder(rows);
  const needle = query.q.trim().toLowerCase();
  const matches = (row) => (
    (!needle || row.haystack.some((text) => text.includes(needle)))
    && (!query.lifecycle || row.lifecycle === query.lifecycle)
    && (!query.category || row.facets.includes(query.category))
    && (!query.market || row.marketCounts[query.market] > 0)
  );
  const base = {
    rows,
    trending,
    counts: lensCounts(rows),
    movers: biggestMovers(rows),
    hasPrices: rows.some((row) => row.price),
    options,
    filtered: Boolean(needle || query.lifecycle || query.category || query.market),
  };

  if (query.lens === 'all') {
    const position = new Map(trending.map((row, index) => [row.id, index]));
    const sorted = rows.filter(matches).sort(compareRows(query.sort, query.dir, position));
    const pageCount = Math.max(1, Math.ceil(sorted.length / PAGE_SIZE));
    const page = Math.min(query.page, pageCount);
    return {
      ...base,
      query: { ...query, page },
      list: sorted.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE),
      total: sorted.length,
      page,
      pageCount,
      early: [],
    };
  }
  const lens = query.lens;
  const list = lens === 'trending'
    ? trending.filter(matches)
    : rows
      .filter((row) => row.rankings[lens].ranked && matches(row))
      .sort((a, b) => a.rankings[lens].rank - b.rankings[lens].rank || byName(a, b));
  return {
    ...base,
    query: { ...query, page: 1 },
    list,
    total: list.length,
    page: 1,
    pageCount: 1,
    early: lens === 'trending' ? rows.filter((row) => !row.ranked && matches(row)).sort(byName) : [],
  };
}

export function formatPublishedAt(value) {
  const date = value ? new Date(value) : null;
  if (!date || Number.isNaN(date.getTime())) return null;
  return `${date.toLocaleString('en-US', {
    timeZone: 'UTC',
    year: 'numeric',
    month: 'short',
    day: 'numeric',
    hour: '2-digit',
    minute: '2-digit',
    hourCycle: 'h23',
  })} UTC`;
}

export function formatShortDate(value) {
  const date = value ? new Date(value) : null;
  if (!date || Number.isNaN(date.getTime())) return null;
  return date.toLocaleDateString('en-US', { timeZone: 'UTC', month: 'short', day: 'numeric' });
}
