import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import apiClient from './client';
import { postThemeEvents } from './telemetry';
import { addItem, bulkAddItems, getWatchlistMemberships } from './userWatchlists';
import {
  recordThemeEvent,
  selectTheme,
  themeMeasurementClient,
} from '../features/themes/measurement/themeSession';

vi.mock('./client', () => ({ default: { get: vi.fn(), post: vi.fn() } }));
vi.mock('./telemetry', () => ({ postThemeEvents: vi.fn(async () => ({ status: 'stored' })) }));

const GEN = '30000000-0000-4000-8000-000000000001';
const MEMORY = '20000000-0000-4000-8000-000000000001';
const SEMIS = '20000000-0000-4000-8000-000000000002';
const theme = (id, symbols) => ({
  economic_theme_id: id,
  constituents: symbols.map((canonical_symbol) => ({ canonical_symbol })),
});
const sent = () => postThemeEvents.mock.calls.flatMap(([batch]) => batch)
  .filter((event) => event.event !== 'entry');
const settle = () => new Promise((resolve) => { setTimeout(resolve, 0); });
const symbols = (prefix, count) => Array.from({ length: count }, (_, index) => `${prefix}${index}`);
const items = (list) => list.map((symbol) => ({ symbol }));

function measure() {
  themeMeasurementClient({
    runtime: { enabled: true, workspace_stage: 'control', release: 'unknown' },
    supportedMarkets: ['US', 'HK'],
    themesEnabled: true,
    economicAuthority: true,
  });
  recordThemeEvent('entry', 'overview');
  selectTheme(theme(MEMORY, ['MU', '0700.HK']), GEN);
}

describe('watchlist additions', () => {
  beforeEach(() => {
    sessionStorage.clear();
    apiClient.post.mockReset();
    postThemeEvents.mockReset();
  });
  afterEach(() => vi.useRealTimers());

  it('records a confirmed new member addition', async () => {
    measure();
    apiClient.post.mockResolvedValue({ data: { id: 1, symbol: 'MU' } });

    await expect(addItem(7, { symbol: 'mu' })).resolves.toEqual({ id: 1, symbol: 'MU' });
    await settle();
    expect(sent()).toMatchObject([{
      event: 'watchlist_added', surface: 'watchlist', theme_id: MEMORY, generation_id: GEN,
      reason: 'member', eligible_count: 1,
    }]);
  });

  it('records a rejected addition as a failure, never as an addition', async () => {
    measure();
    const error = Object.assign(new Error('exists'), { response: { status: 400 } });
    apiClient.post.mockRejectedValue(error);

    await expect(addItem(7, { symbol: 'MU' })).rejects.toBe(error);
    await settle();
    expect(sent()).toMatchObject([{ event: 'action_failed', surface: 'watchlist', reason: 'rejected' }]);
  });

  it('records only the symbols a bulk add created, attributed when it started', async () => {
    measure();
    let respond;
    apiClient.post.mockReturnValue(new Promise((resolve) => { respond = resolve; }));

    const pending = bulkAddItems(7, ['MU', '0700.HK', 'AAPL']);
    selectTheme(theme(SEMIS, ['AAPL']), GEN);
    respond({ data: [{ symbol: '0700.HK' }, { symbol: 'AAPL' }] });
    await pending;
    await settle();

    expect(sent().map(({ event, theme_id, reason }) => [event, theme_id, reason])).toEqual([
      ['watchlist_added', MEMORY, 'member'],
      ['watchlist_added', MEMORY, 'non_member'],
    ]);
  });

  it('counts every item a bulk add created, members first', async () => {
    measure();
    const members = symbols('M', 150);
    selectTheme(theme(MEMORY, members), GEN);
    const created = items([...symbols('X', 101), ...members]);
    apiClient.post.mockResolvedValue({ data: created });

    await bulkAddItems(7, created.map(({ symbol }) => symbol));
    await settle();

    expect(sent().map(({ reason, eligible_count: count }) => [reason, count])).toEqual([
      ['member', 150], ['non_member', 101],
    ]);
  });

  it('keeps events queued behind a stalled flush when a bulk add lands', async () => {
    let release;
    postThemeEvents.mockImplementationOnce(() => new Promise((resolve) => { release = resolve; }));
    measure();
    for (let i = 0; i < 150; i += 1) recordThemeEvent('evidence_open', 'detail');
    await settle();
    expect(postThemeEvents).toHaveBeenCalledTimes(1);
    const created = items(symbols('X', 2000));
    apiClient.post.mockResolvedValue({ data: created });

    await bulkAddItems(7, created.map(({ symbol }) => symbol));
    release({ status: 'stored' });
    await settle();

    expect(sent().filter(({ event }) => event === 'evidence_open')).toHaveLength(150);
    expect(sent().filter(({ event }) => event === 'watchlist_added')).toMatchObject([
      { reason: 'non_member', eligible_count: 2000 },
    ]);
  });

  it('completes a bulk add while telemetry is down and stops retrying', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout'] });
    postThemeEvents.mockRejectedValue(new Error('offline'));
    measure();
    const created = items(symbols('X', 2000));
    apiClient.post.mockResolvedValue({ data: created });

    await expect(bulkAddItems(7, created.map(({ symbol }) => symbol))).resolves.toBe(created);
    await vi.runAllTimersAsync();

    expect(vi.getTimerCount()).toBe(0);
    expect(new Set(sent().map(({ event_id: id }) => id)).size).toBe(1);
  });

  it('sends nothing without a measurement session', async () => {
    apiClient.post.mockResolvedValue({ data: [{ symbol: 'MU' }] });

    await expect(bulkAddItems(7, ['MU'])).resolves.toEqual([{ symbol: 'MU' }]);
    await settle();
    expect(postThemeEvents).not.toHaveBeenCalled();
  });
});

describe('watchlist memberships', () => {
  const answer = async (_, { params }) => ({
    data: {
      memberships: Object.fromEntries(
        params.symbols.split(',').map((symbol) => [symbol, symbol === '0700.HK' ? [3] : []]),
      ),
    },
  });

  beforeEach(() => {
    apiClient.get.mockReset();
    apiClient.get.mockImplementation(answer);
  });

  it('asks once for a short list', async () => {
    expect(await getWatchlistMemberships(['MSFT', '0700.HK'])).toEqual({ memberships: { MSFT: [], '0700.HK': [3] } });
    expect(apiClient.get).toHaveBeenCalledOnce();
    expect(apiClient.get).toHaveBeenCalledWith('/v1/user-watchlists/memberships', { params: { symbols: 'MSFT,0700.HK' } });
  });

  it('splits 2,000 symbols into lookups within the 2,000-character query limit', async () => {
    const list = Array.from({ length: 2000 }, (_, index) => `${String(index).padStart(4, '0')}.HK`);

    const { memberships } = await getWatchlistMemberships(list);

    const queries = apiClient.get.mock.calls.map(([, { params }]) => params.symbols);
    expect(Math.max(...queries.map((query) => query.length))).toBeLessThanOrEqual(2000);
    expect(queries.join(',')).toBe(list.join(','));
    expect(Object.keys(memberships)).toHaveLength(2000);
    expect(memberships['0700.HK']).toEqual([3]);
  });
});
