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

// A dehydrate pass asks about every query synchronously, so each family's
// newest timestamp is computed once per pass and dropped on the next
// microtask, before the cache can change.
let latestByCache = null;

const latestUpdatedAt = (queryCache, root) => {
  if (!latestByCache) {
    latestByCache = new WeakMap();
    queueMicrotask(() => { latestByCache = null; });
  }
  let latest = latestByCache.get(queryCache);
  if (!latest) {
    latest = new Map();
    for (const query of queryCache.getAll()) {
      const family = query.queryKey[0];
      if (LATEST_ONLY_QUERY_ROOTS.has(family) && query.state.status === 'success') {
        latest.set(family, Math.max(latest.get(family) ?? 0, query.state.dataUpdatedAt ?? 0));
      }
    }
    latestByCache.set(queryCache, latest);
  }
  return latest.get(root) ?? 0;
};

export const shouldDehydratePersistedQuery = (query, queryCache) => {
  if (query.state.status !== 'success') return false;
  const root = query.queryKey[0];
  if (!PERSISTED_QUERY_ROOTS.has(root)) return false;
  if (!LATEST_ONLY_QUERY_ROOTS.has(root) || !queryCache) return true;
  return (query.state.dataUpdatedAt ?? 0) >= latestUpdatedAt(queryCache, root);
};
