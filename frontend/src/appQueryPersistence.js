// Only small queries a reload needs for its first paint go to localStorage.
// Every write serializes the whole persisted set on the main thread, so bulky
// or high-churn families (matrices, details, fundamentals, polls) refetch.
// The groups/breadth bootstraps stay out: their queryFn seeds the page's
// live caches, and a restored bootstrap skips it, so every live query
// would fetch on reload instead of the one bootstrap request.
const PERSISTED_QUERY_ROOTS = new Set([
  'appCapabilities',
  'dailySnapshot',
  'strategyProfiles',
  'strategyProfile',
  'scanResultsQuery',
  'scanSocialSymbols',
  'userWatchlists',
]);

// Families where a reload only needs the most recently loaded entry. Every
// page / sort / filter variant of the scan results table is a separate
// sizeable query; persisting all of them bloats each (synchronous) cache
// write and pushes localStorage toward its quota.
const LATEST_ONLY_QUERY_ROOTS = new Set([
  'scanResultsQuery',
  'scanSocialSymbols',
]);

export const PERSISTED_QUERY_CACHE_BUSTER = 'v5';

const isLatestInFamily = (query, queryCache) => {
  const root = query.queryKey[0];
  const updatedAt = query.state.dataUpdatedAt ?? 0;
  for (const other of queryCache.getAll()) {
    if (
      other !== query
      && other.queryKey[0] === root
      && other.state.status === 'success'
      && (other.state.dataUpdatedAt ?? 0) > updatedAt
    ) {
      return false;
    }
  }
  return true;
};

export const shouldDehydratePersistedQuery = (query, queryCache) => {
  if (query.state.status !== 'success') return false;
  const root = query.queryKey[0];
  if (!PERSISTED_QUERY_ROOTS.has(root)) return false;
  if (!LATEST_ONLY_QUERY_ROOTS.has(root) || !queryCache) return true;
  return isLatestInFamily(query, queryCache);
};
