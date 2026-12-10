/**
 * Price history API functions and query utilities
 * Shared across components that need to fetch/prefetch price data
 */
import apiClient from './client';

/**
 * Fetch price history data for a symbol
 * @param {string} symbol - Stock symbol
 * @param {string} period - Time period (default: '6mo')
 * @returns {Promise<Array>} Price history data with OHLCV and moving averages
 */
export const fetchPriceHistory = async (symbol, period = '6mo') => {
  const response = await apiClient.get(`/v1/stocks/${symbol}/history`, {
    params: { period },
  });
  return response.data;
};

/**
 * Fetch the RS line (stock / market benchmark) and blue-dot dates for a symbol.
 * @param {string} symbol - Stock symbol
 * @param {string} period - Time period (default: '6mo')
 * @returns {Promise<{symbol: string, benchmark_symbol: string, rs_line: Array<{time: string, value: number}>, blue_dots: string[]}>}
 */
export const fetchRSLine = async (symbol, period = '6mo') => {
  const response = await apiClient.get(`/v1/stocks/${symbol}/rs-line`, {
    params: { period },
  });
  return response.data;
};

/**
 * Fetch OHLCV history for many symbols in a single request.
 * @param {string[]} symbols - Ticker symbols (case-insensitive, deduped server-side)
 * @param {string} period - Time period (default: '6mo')
 * @returns {Promise<{data: Record<string, Array>, missing: string[]}>}
 */
export const fetchPriceHistoryBatch = async (symbols, period = '6mo') => {
  const response = await apiClient.post('/v1/stocks/history/batch', { symbols, period });
  return response.data;
};

/**
 * Query key factory for price history queries
 * Ensures consistent cache key usage across the app
 */
export const priceHistoryKeys = {
  all: ['priceHistory'],
  symbol: (symbol, period = '6mo') => ['priceHistory', symbol, period],
  rsLine: (symbol, period = '6mo') => ['priceHistory', 'rsLine', symbol, period],
  batch: (symbols, period = '6mo') => [
    'priceHistory',
    'batch',
    period,
    [...symbols].map((s) => String(s).toUpperCase()).sort().join(','),
  ],
};

/**
 * Default stale time for price history queries (5 minutes)
 * Price data doesn't change frequently during market hours
 */
export const PRICE_HISTORY_STALE_TIME = 300000;

// Symbols with a batch request in flight, per query client, keyed
// `${period}:${symbol}`. Batches land in the cache only when they finish,
// so this keeps an overlapping batch from requesting them again.
const pendingBatchKeys = new WeakMap();

/**
 * Fetch a batch of symbols and hydrate React Query's per-symbol caches.
 *
 * Symbols already cached and fresh are skipped to keep the request small.
 * Returns the raw batch response (`{ data, missing }`) for callers that
 * need it; most callers only care about the side effect.
 */
export const prefetchPriceHistoryBatch = async (
  queryClient,
  symbols,
  period = '6mo',
  { staleTime = PRICE_HISTORY_STALE_TIME } = {},
) => {
  if (!queryClient || !Array.isArray(symbols) || symbols.length === 0) {
    return { data: {}, missing: [] };
  }

  if (!pendingBatchKeys.has(queryClient)) pendingBatchKeys.set(queryClient, new Set());
  const pending = pendingBatchKeys.get(queryClient);
  const seen = new Set();
  const toFetch = [];
  symbols.forEach((raw) => {
    if (typeof raw !== 'string') return;
    const sym = raw.trim().toUpperCase();
    if (!sym || seen.has(sym)) return;
    seen.add(sym);

    const queryKey = priceHistoryKeys.symbol(sym, period);
    const state = queryClient.getQueryState(queryKey);
    const isFresh =
      state?.data
      && state.dataUpdatedAt
      && Date.now() - state.dataUpdatedAt < staleTime;
    if (!isFresh && !pending.has(`${period}:${sym}`)) {
      toFetch.push(sym);
    }
  });

  if (toFetch.length === 0) {
    return { data: {}, missing: [] };
  }

  const pendingKeys = toFetch.map((sym) => `${period}:${sym}`);
  pendingKeys.forEach((key) => pending.add(key));
  try {
    const batch = await fetchPriceHistoryBatch(toFetch, period);
    const data = batch?.data || {};
    Object.entries(data).forEach(([sym, points]) => {
      queryClient.setQueryData(priceHistoryKeys.symbol(sym, period), points);
    });
    return batch;
  } catch (error) {
    return { data: {}, missing: toFetch, error };
  } finally {
    pendingKeys.forEach((key) => pending.delete(key));
  }
};
