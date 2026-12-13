/**
 * API client for User-defined Watchlists feature.
 * Handles CRUD operations for watchlists and items.
 */
import apiClient from './client';
import {
  failureReason,
  recordThemeEvent,
  startThemeAction,
} from '../features/themes/measurement/themeSession';

const BASE_PATH = '/v1/user-watchlists';
const MAX_ADDITION_EVENTS = 100;

/**
 * Posts an addition and records each item the server created (it rejects or
 * skips symbols already listed) as a theme measurement outcome, attributed to
 * the selection when the request started.
 */
async function postAddition(path, body) {
  const attribute = startThemeAction();
  let response;
  try {
    response = await apiClient.post(path, body);
  } catch (error) {
    if (attribute) {
      recordThemeEvent('action_failed', 'watchlist', { ...attribute([]), reason: failureReason(error) });
    }
    throw error;
  }
  const additions = (attribute ? [response.data].flat() : [])
    .map((item) => attribute([item.symbol]))
    .sort((a, b) => Number(b.reason === 'member') - Number(a.reason === 'member'));
  // ponytail: members first and at most 100 per request, so a bulk add of up
  // to 2000 symbols cannot overflow the 200-event queue; beyond 100 created
  // items the per-addition metric undercounts. Batch events if that matters.
  for (const fields of additions.slice(0, MAX_ADDITION_EVENTS)) {
    recordThemeEvent('watchlist_added', 'watchlist', fields);
  }
  return response.data;
}

// ================= Watchlists =================

/**
 * Get all user watchlists.
 * @returns {Promise<Object>} List of watchlists
 */
export const getWatchlists = async () => {
  const response = await apiClient.get(BASE_PATH);
  return response.data;
};

/**
 * Get watchlist memberships for one or more symbols.
 * @param {string[]} symbols - Symbols whose memberships should be returned
 * @returns {Promise<Object>} Map of normalized symbols to watchlist IDs
 */
export const getWatchlistMemberships = async (symbols) => {
  const response = await apiClient.get(`${BASE_PATH}/memberships`, {
    params: { symbols: symbols.join(',') },
  });
  return response.data;
};

/**
 * Create a new watchlist.
 * @param {Object} watchlistData - Watchlist data { name, description?, color? }
 * @returns {Promise<Object>} Created watchlist
 */
export const createWatchlist = async (watchlistData) => {
  const response = await apiClient.post(BASE_PATH, watchlistData);
  return response.data;
};

/**
 * Update a watchlist.
 * @param {number} watchlistId - The watchlist ID
 * @param {Object} updates - Fields to update
 * @returns {Promise<Object>} Updated watchlist
 */
export const updateWatchlist = async (watchlistId, updates) => {
  const response = await apiClient.put(`${BASE_PATH}/${watchlistId}`, updates);
  return response.data;
};

/**
 * Delete a watchlist (cascades to items).
 * @param {number} watchlistId - The watchlist ID
 * @returns {Promise<Object>} Deletion confirmation
 */
export const deleteWatchlist = async (watchlistId) => {
  const response = await apiClient.delete(`${BASE_PATH}/${watchlistId}`);
  return response.data;
};

/**
 * Reorder watchlists.
 * @param {number[]} watchlistIds - Array of watchlist IDs in new order
 * @returns {Promise<Object>} Reorder confirmation
 */
export const reorderWatchlists = async (watchlistIds) => {
  const response = await apiClient.put(`${BASE_PATH}/reorder`, {
    watchlist_ids: watchlistIds,
  });
  return response.data;
};

/**
 * Get complete watchlist data with items, sparklines, and price changes.
 * @param {number} watchlistId - The watchlist ID
 * @returns {Promise<Object>} Watchlist data with market info
 */
export const getWatchlistData = async (watchlistId) => {
  const response = await apiClient.get(`${BASE_PATH}/${watchlistId}/data`);
  return response.data;
};

/**
 * Get a watchlist's symbols in display order, without market data.
 * @param {number} watchlistId - The watchlist ID
 * @returns {Promise<Object>} { symbols }
 */
export const getWatchlistSymbols = async (watchlistId) => {
  const response = await apiClient.get(`${BASE_PATH}/${watchlistId}/symbols`);
  return response.data;
};

export const getWatchlistStewardship = async (watchlistId, profile, asOfDate) => {
  const response = await apiClient.get(`${BASE_PATH}/${watchlistId}/stewardship`, {
    params: {
      ...(profile ? { profile } : {}),
      ...(asOfDate ? { as_of_date: asOfDate } : {}),
    },
  });
  return response.data;
};

// ================= Items =================

/**
 * Add a stock to a watchlist.
 * @param {number} watchlistId - The watchlist ID
 * @param {Object} itemData - Item data { symbol, display_name?, notes? }
 * @returns {Promise<Object>} Created item
 */
export const addItem = (watchlistId, itemData) => postAddition(
  `${BASE_PATH}/${watchlistId}/items`,
  itemData,
);

/**
 * Add multiple stocks to a watchlist at once.
 * @param {number} watchlistId - The watchlist ID
 * @param {string[]} symbols - Array of stock symbols
 * @returns {Promise<Object[]>} Array of created items
 */
export const bulkAddItems = (watchlistId, symbols) => postAddition(
  `${BASE_PATH}/${watchlistId}/items/bulk`,
  { symbols },
);

/**
 * Import pasted text or CSV content into a watchlist.
 * @param {number} watchlistId - The watchlist ID
 * @param {Object} payload - Import payload { content, format? }
 * @returns {Promise<Object>} Partial-success import result
 */
export const importItems = async (watchlistId, payload) => {
  const response = await apiClient.post(
    `${BASE_PATH}/${watchlistId}/items/import`,
    payload
  );
  return response.data;
};

/**
 * Remove an item from a watchlist.
 * @param {number} itemId - The item ID
 * @returns {Promise<Object>} Deletion confirmation
 */
export const removeItem = async (itemId) => {
  const response = await apiClient.delete(`${BASE_PATH}/items/${itemId}`);
  return response.data;
};

/**
 * Reorder items within a watchlist.
 * @param {number} watchlistId - The watchlist ID
 * @param {number[]} itemIds - Array of item IDs in new order
 * @returns {Promise<Object>} Reorder confirmation
 */
export const reorderItems = async (watchlistId, itemIds) => {
  const response = await apiClient.put(
    `${BASE_PATH}/${watchlistId}/items/reorder`,
    { item_ids: itemIds }
  );
  return response.data;
};
