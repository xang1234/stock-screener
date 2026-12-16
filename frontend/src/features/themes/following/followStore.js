import { useEffect, useSyncExternalStore } from 'react';

// Follows live on this device only: one versioned localStorage record, never
// synced to an account and independent of watchlists.
export const FOLLOW_STORE_KEY = 'economicThemes.follows';
const VERSION = 1;
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

const uuidOf = (value) => (
  typeof value === 'string' && UUID_PATTERN.test(value.trim()) ? value.trim().toLowerCase() : null
);
const marketOf = (value) => (typeof value === 'string' && value.trim() ? value.trim().toUpperCase() : null);
const textOf = (value) => (typeof value === 'string' && value ? value : null);
const timeOf = (value) => (textOf(value) && !Number.isNaN(Date.parse(value)) ? value : null);

export const followKey = (themeId, market) => `${themeId}|${market ?? ''}`;
const keyOf = (follow) => followKey(follow.themeId, follow.market);

function parseFollow(raw) {
  const themeId = uuidOf(raw?.themeId);
  if (!themeId) return null;
  return {
    themeId,
    market: marketOf(raw.market),
    name: textOf(raw.name),
    followedAt: timeOf(raw.followedAt),
    lastSeenGenerationId: uuidOf(raw.lastSeenGenerationId),
    lastSeenPublishedAt: timeOf(raw.lastSeenPublishedAt),
    lastSeenThemeId: uuidOf(raw.lastSeenThemeId),
    mergedFrom: (Array.isArray(raw.mergedFrom) ? raw.mergedFrom : [])
      .map((row) => ({ themeId: uuidOf(row?.themeId), name: textOf(row?.name) }))
      .filter((row) => row.themeId),
    // Read while retired: a retirement already acknowledged is not news.
    retiredSeen: raw.retiredSeen === true,
  };
}

const seenAt = (follow) => Date.parse(follow.lastSeenPublishedAt ?? '') || -Infinity;

// One theme and market followed twice: the older last-seen publication wins,
// so coalescing never hides a change either follow had not seen.
function combine(kept, other) {
  const seen = seenAt(other) < seenAt(kept) ? other : kept;
  const mergedFrom = [...kept.mergedFrom];
  for (const row of other.mergedFrom) {
    if (!mergedFrom.some(({ themeId }) => themeId === row.themeId)) mergedFrom.push(row);
  }
  return {
    ...kept,
    name: kept.name ?? other.name,
    followedAt: kept.followedAt ?? other.followedAt,
    lastSeenGenerationId: seen.lastSeenGenerationId,
    lastSeenPublishedAt: seen.lastSeenPublishedAt,
    lastSeenThemeId: seen.lastSeenThemeId ?? seen.themeId,
    retiredSeen: kept.retiredSeen && other.retiredSeen,
    mergedFrom,
  };
}

function normalize(follows) {
  const byKey = new Map();
  for (const follow of follows) {
    const key = keyOf(follow);
    byKey.set(key, byKey.has(key) ? combine(byKey.get(key), follow) : follow);
  }
  return [...byKey.values()];
}

const changed = (next, follows) => next.some((row, index) => row !== follows[index]);

function coalesce(follows, targets) {
  const moved = follows.map((follow) => {
    const target = targets.get(follow.themeId);
    if (!target?.themeId || target.themeId === follow.themeId) return follow;
    return {
      ...follow,
      themeId: target.themeId,
      name: target.name ?? follow.name,
      lastSeenThemeId: follow.lastSeenThemeId ?? follow.themeId,
      mergedFrom: [...follow.mergedFrom, { themeId: follow.themeId, name: follow.name }],
      retiredSeen: false, // only the merged theme's retirement was read
    };
  });
  return changed(moved, follows) ? normalize(moved) : follows;
}

function rename(follows, names) {
  const next = follows.map((follow) => {
    const name = names.get(follow.themeId);
    return name && name !== follow.name ? { ...follow, name } : follow;
  });
  return changed(next, follows) ? next : follows;
}

function parseRecord(raw) {
  if (raw == null) return { saved: true, follows: [] };
  let record;
  try {
    record = JSON.parse(raw);
  } catch {
    return { saved: true, follows: [] }; // corrupted: the next write replaces it
  }
  // A newer app version wrote it; keep its data intact.
  if (Number.isInteger(record?.version) && record.version > VERSION) return { saved: false, follows: [] };
  const rows = record?.version === VERSION && Array.isArray(record.follows) ? record.follows : [];
  return { saved: true, follows: normalize(rows.map(parseFollow).filter(Boolean)) };
}

const listeners = new Set();
// Set once storage cannot hold the follows; this page load keeps them in memory.
let memory = null;
let cache = { raw: undefined, snapshot: null };

/** The follows and whether they are saved on this device. */
export function getFollows() {
  if (memory) return memory;
  let raw;
  try {
    raw = globalThis.localStorage.getItem(FOLLOW_STORE_KEY);
  } catch {
    memory = { saved: false, follows: [] }; // blocked site data throws on access
    return memory;
  }
  if (raw !== cache.raw) cache = { raw, snapshot: parseRecord(raw) };
  return cache.snapshot;
}

function commit(update) {
  const current = getFollows();
  const follows = update(current.follows);
  if (follows === current.follows) return;
  if (current.saved) {
    try {
      globalThis.localStorage.setItem(FOLLOW_STORE_KEY, JSON.stringify({ version: VERSION, follows }));
      listeners.forEach((listener) => listener());
      return;
    } catch {
      // full or blocked: fall through to memory
    }
  }
  memory = { saved: false, follows };
  listeners.forEach((listener) => listener());
}

export function subscribeFollows(listener) {
  // Another tab's write arrives as a storage event.
  const onStorage = (event) => {
    if (event.key === FOLLOW_STORE_KEY || event.key === null) listener();
  };
  listeners.add(listener);
  window.addEventListener('storage', onStorage);
  return () => {
    listeners.delete(listener);
    window.removeEventListener('storage', onStorage);
  };
}

export const useFollows = () => useSyncExternalStore(subscribeFollows, getFollows, getFollows);

/** Follows a theme in a market, read as of the publication it was followed in. */
export function followTheme({
  themeId, market, name, generationId, publishedAt, lastSeenThemeId, mergedFrom,
}) {
  const follow = parseFollow({
    themeId,
    market,
    name,
    followedAt: new Date().toISOString(),
    lastSeenGenerationId: generationId,
    lastSeenPublishedAt: publishedAt,
    lastSeenThemeId: lastSeenThemeId ?? themeId,
    mergedFrom,
  });
  if (!follow) return;
  commit((follows) => (follows.some((row) => keyOf(row) === keyOf(follow)) ? follows : [...follows, follow]));
}

export function unfollowTheme(key) {
  commit((follows) => {
    const next = follows.filter((row) => keyOf(row) !== key);
    return next.length === follows.length ? follows : next;
  });
}

/**
 * Marks entries (from `followEntries`) read at `catalog`'s publication. A
 * retired theme keeps the last publication it was seen in.
 */
export function markFollowsRead(entries, catalog) {
  const retired = new Map(entries.map((entry) => [entry.key, entry.retired]));
  commit((follows) => {
    if (!follows.some((follow) => retired.has(keyOf(follow)))) return follows;
    return follows.map((follow) => {
      if (!retired.has(keyOf(follow))) return follow;
      return retired.get(keyOf(follow))
        ? { ...follow, retiredSeen: true }
        : {
          ...follow,
          lastSeenGenerationId: catalog.generation_id,
          lastSeenPublishedAt: catalog.published_at ?? null,
          lastSeenThemeId: follow.themeId,
          retiredSeen: false,
        };
    });
  });
}

/** Moves follows of merged themes onto their targets: `targets` maps a merged ID to { themeId, name }. */
export function coalesceFollows(targets) {
  commit((follows) => coalesce(follows, targets));
}

/** Applies a catalog's merges and refreshes the display names it publishes. */
export function reconcileFollows(catalog) {
  const names = new Map((catalog?.themes ?? []).map((theme) => [theme.economic_theme_id, theme.display_name || null]));
  const targets = new Map((catalog?.redirects ?? []).map((row) => {
    const themeId = row.canonical_theme_id ?? row.target_theme_id;
    return [row.source_theme_id, { themeId, name: names.get(themeId) ?? null }];
  }));
  commit((follows) => rename(coalesce(follows, targets), names));
}

/** Keeps follows on the catalog's live IDs and names while it is shown. */
export function useReconcileFollows(catalog) {
  useEffect(() => {
    if (catalog) reconcileFollows(catalog);
  }, [catalog]);
}

/**
 * Each follow against `catalog`: retired when the publication lacks the
 * theme, unread when it was published again since last seen.
 */
export function followEntries(follows, catalog) {
  const themes = new Map((catalog?.themes ?? []).map((theme) => [theme.economic_theme_id, theme]));
  return follows.map((follow) => {
    const theme = themes.get(follow.themeId);
    return {
      key: keyOf(follow),
      follow,
      name: theme?.display_name || follow.name || 'Unnamed theme',
      retired: !theme,
      unread: theme ? follow.lastSeenGenerationId !== catalog.generation_id : !follow.retiredSeen,
    };
  });
}
