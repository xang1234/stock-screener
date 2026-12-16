import { act, renderHook } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const KEY = 'economicThemes.follows';
const GEN_1 = '30000000-0000-4000-8000-000000000001';
const GEN_2 = '30000000-0000-4000-8000-000000000002';
const GEN_3 = '30000000-0000-4000-8000-000000000003';
const MEMORY = '20000000-0000-4000-8000-000000000001';
const SEMIS = '20000000-0000-4000-8000-000000000002';
const OLD = '20000000-0000-4000-8000-000000000003';
const AT_1 = '2026-12-10T14:30:00+00:00';
const AT_2 = '2026-12-11T14:30:00+00:00';
const AT_3 = '2026-12-12T14:30:00+00:00';

let store;
// A fresh module is a page reload: only localStorage survives it.
const reload = async () => {
  vi.resetModules();
  store = await import('./followStore');
  return store;
};
const follow = (themeId, fields = {}) => store.followTheme({
  themeId, market: 'US', name: 'AI Memory', generationId: GEN_1, publishedAt: AT_1, ...fields,
});
const catalogOf = (generationId, publishedAt, themes, redirects = []) => ({
  generation_id: generationId,
  published_at: publishedAt,
  themes: themes.map(([id, name]) => ({ economic_theme_id: id, display_name: name })),
  redirects,
});
const stored = () => JSON.parse(localStorage.getItem(KEY));

beforeEach(async () => {
  localStorage.clear();
  await reload();
});

afterEach(() => {
  vi.restoreAllMocks();
});

describe('follow store', () => {
  it('keeps follows across a reload in a versioned record', async () => {
    follow(MEMORY);
    await reload();

    expect(store.getFollows()).toEqual({
      saved: true,
      follows: [expect.objectContaining({
        themeId: MEMORY,
        market: 'US',
        name: 'AI Memory',
        lastSeenGenerationId: GEN_1,
        lastSeenPublishedAt: AT_1,
        mergedFrom: [],
      })],
    });
    expect(stored().version).toBe(1);
    expect(Date.parse(stored().follows[0].followedAt)).not.toBeNaN();
  });

  it('keeps one follow per normalized theme and market', () => {
    follow(MEMORY);
    follow(MEMORY.toUpperCase(), { market: ' us ' });
    follow(MEMORY, { market: 'HK' });

    expect(store.getFollows().follows.map(({ themeId, market }) => [themeId, market])).toEqual([
      [MEMORY, 'US'],
      [MEMORY, 'HK'],
    ]);
  });

  it('reads past corrupted storage and replaces it on the next follow', async () => {
    localStorage.setItem(KEY, '{not json');
    await reload();
    expect(store.getFollows()).toEqual({ saved: true, follows: [] });

    follow(MEMORY);
    expect(stored().follows).toHaveLength(1);
  });

  it('drops invalid stored rows and merges duplicates keeping the older last-seen publication', async () => {
    localStorage.setItem(KEY, JSON.stringify({
      version: 1,
      follows: [
        { themeId: MEMORY, market: 'US', lastSeenGenerationId: GEN_2, lastSeenPublishedAt: AT_2 },
        { themeId: 'not-a-uuid', market: 'US' },
        null,
        { themeId: MEMORY, market: 'us', lastSeenGenerationId: GEN_1, lastSeenPublishedAt: AT_1 },
      ],
    }));
    await reload();

    expect(store.getFollows().follows).toEqual([
      expect.objectContaining({ themeId: MEMORY, market: 'US', lastSeenGenerationId: GEN_1 }),
    ]);
  });

  it('never overwrites follows saved by a newer version', async () => {
    const newer = JSON.stringify({ version: 2, follows: [{ id: 'x' }] });
    localStorage.setItem(KEY, newer);
    await reload();

    follow(MEMORY);

    expect(localStorage.getItem(KEY)).toBe(newer);
    expect(store.getFollows()).toEqual({ saved: false, follows: [expect.objectContaining({ themeId: MEMORY })] });
  });

  it('follows in memory when site storage is blocked', async () => {
    const descriptor = Object.getOwnPropertyDescriptor(globalThis, 'localStorage');
    Object.defineProperty(globalThis, 'localStorage', {
      configurable: true,
      get() { throw new DOMException('blocked', 'SecurityError'); },
    });
    try {
      await reload();
      expect(store.getFollows()).toEqual({ saved: false, follows: [] });
      follow(MEMORY);
      expect(store.getFollows()).toEqual({ saved: false, follows: [expect.objectContaining({ themeId: MEMORY })] });
    } finally {
      Object.defineProperty(globalThis, 'localStorage', descriptor);
    }
  });

  it('keeps a follow the full store refused for the rest of the page load', () => {
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });

    follow(MEMORY);
    follow(SEMIS, { name: 'Semiconductors' });

    expect(store.getFollows().saved).toBe(false);
    expect(store.getFollows().follows.map(({ themeId }) => themeId)).toEqual([MEMORY, SEMIS]);
    expect(localStorage.getItem(KEY)).toBeNull();
  });

  it('updates a mounted reader when another tab changes the follows', () => {
    const { result } = renderHook(() => store.useFollows());
    expect(result.current.follows).toEqual([]);

    act(() => {
      localStorage.setItem(KEY, JSON.stringify({
        version: 1,
        follows: [{ themeId: SEMIS, market: 'US', name: 'Semiconductors', lastSeenGenerationId: GEN_1 }],
      }));
      window.dispatchEvent(new StorageEvent('storage', { key: KEY }));
    });

    expect(result.current.follows).toEqual([expect.objectContaining({ themeId: SEMIS })]);
  });

  it('marks read and unfollows durably', async () => {
    follow(MEMORY);
    follow(SEMIS, { name: 'Semiconductors' });
    const catalog = catalogOf(GEN_2, AT_2, [[MEMORY, 'AI Memory'], [SEMIS, 'Semiconductors']]);

    const before = store.followEntries(store.getFollows().follows, catalog);
    expect(before.map(({ unread }) => unread)).toEqual([true, true]);

    store.markFollowsRead([before[0]], catalog);
    store.unfollowTheme(before[1].key);
    await reload();

    const after = store.followEntries(store.getFollows().follows, catalog);
    expect(after).toEqual([expect.objectContaining({ unread: false, retired: false, name: 'AI Memory' })]);
    expect(after[0].follow).toEqual(expect.objectContaining({ lastSeenGenerationId: GEN_2, lastSeenPublishedAt: AT_2 }));
  });

  it('coalesces a merged follow into its target once, keeping its unread changes and a merged-from note', () => {
    follow(OLD, { name: 'HBM Memory' });
    follow(MEMORY, { generationId: GEN_2, publishedAt: AT_2 });
    const catalog = catalogOf(
      GEN_3,
      AT_3,
      [[MEMORY, 'AI Memory']],
      [{ source_theme_id: OLD, target_theme_id: MEMORY, canonical_theme_id: MEMORY }],
    );

    store.reconcileFollows(catalog);
    store.reconcileFollows(catalog);

    expect(store.getFollows().follows).toEqual([expect.objectContaining({
      themeId: MEMORY,
      market: 'US',
      name: 'AI Memory',
      lastSeenGenerationId: GEN_1,
      lastSeenThemeId: OLD,
      mergedFrom: [{ themeId: OLD, name: 'HBM Memory' }],
    })]);
    const [entry] = store.followEntries(store.getFollows().follows, catalog);
    expect(entry).toEqual(expect.objectContaining({ unread: true, retired: false }));
  });

  it('follows a merge only history reports', () => {
    follow(OLD, { name: 'HBM Memory' });

    store.coalesceFollows(new Map([[OLD, { themeId: MEMORY, name: 'AI Memory' }]]));

    expect(store.getFollows().follows).toEqual([expect.objectContaining({
      themeId: MEMORY, mergedFrom: [{ themeId: OLD, name: 'HBM Memory' }],
    })]);
  });

  it('keeps a retired follow visible, and once read it stays read without losing its last-seen publication', () => {
    follow(OLD, { name: 'HBM Memory' });
    const catalog = catalogOf(GEN_2, AT_2, [[MEMORY, 'AI Memory']]);

    const [entry] = store.followEntries(store.getFollows().follows, catalog);
    expect(entry).toEqual(expect.objectContaining({ retired: true, unread: true, name: 'HBM Memory' }));

    store.markFollowsRead([entry], catalog);
    const later = catalogOf(GEN_3, AT_3, [[MEMORY, 'AI Memory']]);
    const [read] = store.followEntries(store.getFollows().follows, later);

    expect(read).toEqual(expect.objectContaining({ retired: true, unread: false }));
    expect(read.follow.lastSeenGenerationId).toBe(GEN_1);
  });

  it('does not let a retirement read before a merge hide the target retiring later', () => {
    follow(OLD, { name: 'HBM Memory' });
    store.markFollowsRead(store.followEntries(store.getFollows().follows, catalogOf(GEN_2, AT_2, [])), catalogOf(GEN_2, AT_2, []));

    store.coalesceFollows(new Map([[OLD, { themeId: MEMORY, name: 'AI Memory' }]]));
    const [entry] = store.followEntries(store.getFollows().follows, catalogOf(GEN_3, AT_3, []));

    expect(entry).toEqual(expect.objectContaining({ retired: true, unread: true, name: 'AI Memory' }));
  });
});
