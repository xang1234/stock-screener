// The economic themes overview as data: the URL query, how each ranking is
// presented, and the filtered, sorted page that the table and cards render.

export const PAGE_SIZE = 25;

export const METRICS = [
  {
    key: 'broad_confirmation',
    label: 'Broad Confirmation',
    description: 'Average of the channel percentiles, scored when at least two channels and two independent direct source families agree.',
  },
  {
    key: 'technical_attention',
    label: 'Technical Attention',
    description: 'Recent technical signals on the theme’s stocks.',
  },
  {
    key: 'fundamental_attention',
    label: 'Fundamental Attention',
    description: 'Fundamental evidence over 90 days, weighted toward the last 30.',
  },
  {
    key: 'narrative_attention',
    label: 'Narrative Attention',
    description: 'Narrative evidence over 14 days, weighted toward the last 3.',
  },
  {
    key: 'emerging',
    label: 'Emerging',
    description: 'New source families this week against the prior three weeks. Provisional and reactivated themes only.',
  },
];

export const SORTS = {
  ...Object.fromEntries(METRICS.map(({ key, label }) => [
    key,
    { label, dir: 'desc', value: (row) => row.rankings[key].sortValue },
  ])),
  display_name: { label: 'Name', dir: 'asc', value: (row) => row.name },
  security_count: { label: 'Stock count', dir: 'desc', value: (row) => row.stockCount },
  evidence_breadth: { label: 'Evidence breadth', dir: 'desc', value: (row) => row.sourceFamilies },
};

const VIEWS = ['table', 'cards'];
export const FILTERS_CLEARED = { q: '', lifecycle: '', category: '', market: '' };
export const DEFAULT_QUERY = {
  ...FILTERS_CLEARED,
  sort: 'broad_confirmation',
  dir: 'desc',
  page: 1,
  view: 'table',
};

// Backend reason codes (economic_theme_metrics_service, theme_research) and
// how an investor reads them.
const REASONS = {
  lifecycle_not_emerging: ['not_applicable', 'Only provisional and reactivated themes get an Emerging score.'],
  no_selected_support: ['limited_evidence', 'No supporting evidence in the scoring window.'],
  requires_two_channels_and_two_direct_source_families: [
    'limited_evidence',
    'Needs two channels backed by two independent direct source families.',
  ],
  requires_two_families_on_two_dates: ['limited_evidence', 'Needs two source families on two different dates this week.'],
  not_computed: ['unavailable', 'Not computed for this publication.'],
  not_published: ['unavailable', 'Not published for this theme.'],
  ranking_population_unverified: ['unavailable', 'The ranking population could not be verified.'],
};
const STATE_LABELS = {
  not_applicable: 'Not applicable',
  limited_evidence: 'Limited evidence',
  unavailable: 'Unavailable',
};

const finite = (value) => (typeof value === 'number' && Number.isFinite(value) ? value : null);
const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
const capitalize = (text) => text.charAt(0).toUpperCase() + text.slice(1);
const collator = new Intl.Collator(undefined, { sensitivity: 'base' });

export function parseCatalogQuery(searchParams) {
  const text = (key) => searchParams.get(key)?.trim() ?? '';
  const sort = Object.hasOwn(SORTS, text('sort')) ? text('sort') : DEFAULT_QUERY.sort;
  const dir = ['asc', 'desc'].includes(text('dir')) ? text('dir') : SORTS[sort].dir;
  const page = Number(text('page'));
  return {
    // Untrimmed: the search box writes here on every keystroke.
    q: searchParams.get('q') ?? '',
    lifecycle: text('lifecycle'),
    category: text('category'),
    market: text('market'),
    sort,
    dir,
    page: Number.isInteger(page) && page > 0 ? page : 1,
    view: VIEWS.includes(text('view')) ? text('view') : DEFAULT_QUERY.view,
  };
}

/** Search params holding only what differs from the defaults. */
export function serializeCatalogQuery(query) {
  const defaults = { ...DEFAULT_QUERY, dir: SORTS[query.sort].dir };
  return new URLSearchParams(
    Object.entries(query)
      .filter(([key, value]) => value !== defaults[key])
      .map(([key, value]) => [key, String(value)]),
  );
}

/** A filter or sort change goes back to page 1; a new sort takes its own direction. */
export function nextCatalogQuery(query, patch) {
  const next = { ...query, ...patch };
  if (patch.sort && patch.sort !== query.sort && !patch.dir) next.dir = SORTS[patch.sort].dir;
  if (!('page' in patch) && Object.keys(patch).some((key) => key !== 'view')) next.page = 1;
  return next;
}

/** How one ranking view reads for one theme; only a verified rank sorts. */
export function presentRanking(ranking, cohort) {
  const percentile = finite(ranking?.percentile);
  if (ranking?.eligible === true && ranking.rank != null && percentile !== null) {
    const tied = ranking.tied_count > 1;
    const singleton = cohort?.size === 1;
    return {
      state: 'ranked',
      label: `#${ranking.rank}${tied ? ` (tied · ${ranking.tied_count})` : ''}`,
      percentile: `${percentile.toFixed(0)} pct`,
      cohort: singleton ? 'Only ranked theme' : cohort?.size ? `of ${cohort.size}` : null,
      detail: singleton
        ? 'The only theme ranked in this view, so its percentile has no peers.'
        : `Rank ${ranking.rank}${cohort?.size ? ` of ${cohort.size}` : ''}${
          tied ? `, tied with ${ranking.tied_count - 1} other${ranking.tied_count > 2 ? 's' : ''}` : ''
        }.`,
      sortValue: percentile,
    };
  }
  const code = ranking?.eligible === true ? ranking.rank_reason : ranking?.reason ?? 'not_published';
  const [state, detail] = REASONS[code] ?? ['unavailable', code ? capitalize(code.replaceAll('_', ' ')) : ''];
  return { state, label: STATE_LABELS[state], percentile: null, cohort: null, detail, sortValue: null };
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
      categories.set(facetKey(facet), `${capitalize(facet.dimension)}: ${facet.display_value || facet.value}`);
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

function toRow(theme, cohorts, market) {
  const exposure = theme.exposure ?? {};
  const evidence = theme.evidence ?? {};
  const stockCount = finite(market ? exposure.security_count_by_market?.[market] : exposure.security_count);
  const direct = finite(evidence.direct_observation_count);
  const derived = finite(evidence.derived_observation_count);
  const sourceFamilies = finite(evidence.source_family_count);
  return {
    id: theme.economic_theme_id,
    name: theme.display_name || null,
    mechanism: theme.mechanism || null,
    lifecycle: theme.lifecycle || null,
    rankings: Object.fromEntries(METRICS.map(({ key }) => [
      key,
      presentRanking(theme.rankings?.[key], cohorts?.[key]),
    ])),
    stockCount,
    stockLabel: stockCount === null
      ? 'Unavailable'
      : plural(stockCount, market ? `${market} stock` : 'stock'),
    sourceFamilies,
    evidenceLabel: direct === null || derived === null
      ? 'Unavailable'
      : `${direct} direct · ${derived} derived`,
    sourceFamilyLabel: sourceFamilies === null
      ? 'Source families unavailable'
      : plural(sourceFamilies, 'source family', 'source families'),
  };
}

function compareRows(sort, dir) {
  const { value } = SORTS[sort];
  const sign = dir === 'asc' ? 1 : -1;
  return (a, b) => {
    const left = value(a);
    const right = value(b);
    // Missing values go last whichever way the sort runs.
    const missing = (left === null) - (right === null);
    if (missing) return missing;
    if (left !== null) {
      const order = typeof left === 'string' ? collator.compare(left, right) : left - right;
      if (order) return sign * order;
    }
    return collator.compare(a.name ?? '', b.name ?? '') || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0);
  };
}

/**
 * The page the overview renders. Filter values the catalog does not offer are
 * dropped, and `query` is the query actually applied. A market narrows stock
 * counts and membership only: ranks stay global.
 */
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
  const needle = query.q.trim().toLowerCase();
  const matches = (theme) => (
    (!needle || [theme.display_name, theme.mechanism, ...(theme.aliases ?? [])]
      .some((text) => text?.toLowerCase().includes(needle)))
    && (!query.lifecycle || theme.lifecycle === query.lifecycle)
    && (!query.category || (theme.facets ?? []).some((facet) => facetKey(facet) === query.category))
    && (!query.market || theme.exposure?.security_count_by_market?.[query.market] > 0)
  );
  const rows = themes
    .filter(matches)
    .map((theme) => toRow(theme, catalog.ranking_cohorts, query.market))
    .sort(compareRows(query.sort, query.dir));
  const pageCount = Math.max(1, Math.ceil(rows.length / PAGE_SIZE));
  const page = Math.min(query.page, pageCount);
  return {
    query: { ...query, page },
    rows: rows.slice((page - 1) * PAGE_SIZE, page * PAGE_SIZE),
    total: rows.length,
    page,
    pageCount,
    options,
    filtered: Boolean(needle || query.lifecycle || query.category || query.market),
  };
}

/** A publication time in UTC, or null when there is none to show. */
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
