import { beforeEach, describe, expect, it, vi } from 'vitest';

import apiClient from './client';
import { postThemeEvents } from './telemetry';
import { addItem, bulkAddItems } from './userWatchlists';
import {
  recordThemeEvent,
  selectTheme,
  themeMeasurementClient,
} from '../features/themes/measurement/themeSession';

vi.mock('./client', () => ({ default: { post: vi.fn() } }));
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
    postThemeEvents.mockClear();
  });

  it('records a confirmed new member addition', async () => {
    measure();
    apiClient.post.mockResolvedValue({ data: { id: 1, symbol: 'MU' } });

    await expect(addItem(7, { symbol: 'mu' })).resolves.toEqual({ id: 1, symbol: 'MU' });
    await settle();
    expect(sent()).toMatchObject([{
      event: 'watchlist_added', surface: 'watchlist', theme_id: MEMORY, generation_id: GEN, reason: 'member',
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

  it('keeps a member addition from a bulk add larger than the event queue', async () => {
    measure();
    const created = ['MU', ...Array.from({ length: 250 }, (_, index) => `X${index}`)]
      .map((symbol) => ({ symbol }));
    apiClient.post.mockResolvedValue({ data: created });

    await bulkAddItems(7, created.map(({ symbol }) => symbol));
    await settle();

    const reasons = sent().map(({ reason }) => reason);
    expect(reasons).toHaveLength(100);
    expect(reasons[0]).toBe('member');
  });

  it('records each member a bulk add created', async () => {
    measure();
    apiClient.post.mockResolvedValue({ data: [{ symbol: 'MU' }, { symbol: 'AAPL' }, { symbol: '0700.HK' }] });

    await bulkAddItems(7, ['MU', 'AAPL', '0700.HK']);
    await settle();

    expect(sent().map(({ reason }) => reason)).toEqual(['member', 'member', 'non_member']);
  });

  it('sends nothing without a measurement session', async () => {
    apiClient.post.mockResolvedValue({ data: [{ symbol: 'MU' }] });

    await expect(bulkAddItems(7, ['MU'])).resolves.toEqual([{ symbol: 'MU' }]);
    await settle();
    expect(postThemeEvents).not.toHaveBeenCalled();
  });
});
