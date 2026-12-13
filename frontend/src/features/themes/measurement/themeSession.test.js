import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { postThemeEvents } from '../../../api/telemetry';
import {
  recordThemeEvent,
  selectTheme,
  startThemeAction,
  themeMeasurementClient,
} from './themeSession';

vi.mock('../../../api/telemetry', () => ({
  postThemeEvents: vi.fn(async () => ({ status: 'stored' })),
}));

const RUNTIME = {
  enabled: true,
  workspace_stage: 'control',
  schema_version: 1,
  environment: 'production',
  release: '147c2705',
  device_keys_allowed: false,
  experiment_salt: null,
};
const CONFIG = {
  runtime: RUNTIME,
  supportedMarkets: ['US', 'HK'],
  themesEnabled: true,
  economicAuthority: true,
};
const GEN_1 = '30000000-0000-4000-8000-000000000001';
const MEMORY = '20000000-0000-4000-8000-000000000001';
const SEMIS = '20000000-0000-4000-8000-000000000002';
const MINUTE = 60 * 1000;

const theme = (id, symbols) => ({
  economic_theme_id: id,
  constituents: symbols.map((symbol) => ({ canonical_symbol: symbol, exposure_kind: 'direct' })),
});
const sentEvents = () => postThemeEvents.mock.calls.flatMap(([batch]) => batch);
const settle = () => new Promise((resolve) => { setTimeout(resolve, 0); });
const themeAction = (symbols) => startThemeAction()?.(symbols) ?? null;

describe('themeSession', () => {
  beforeEach(() => {
    sessionStorage.clear();
    localStorage.clear();
    postThemeEvents.mockClear();
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(Date.UTC(2026, 11, 1, 9));
  });
  afterEach(() => vi.useRealTimers());

  it('keeps one client per tab and restores it after a reload', async () => {
    const client = themeMeasurementClient(CONFIG);
    expect(themeMeasurementClient(CONFIG)).toBe(client);
    expect(themeMeasurementClient()).toBe(client);

    vi.resetModules();
    const reloaded = await import('./themeSession');
    expect(reloaded.themeMeasurementClient()?.enabled).toBe(true);
  });

  it('keeps measuring from memory once storage stops accepting writes', async () => {
    vi.resetModules();
    const session = await import('./themeSession');
    session.themeMeasurementClient(CONFIG);
    session.selectTheme(theme(MEMORY, ['MU']), GEN_1);
    // Quota exhausted: reads still work and return what was stored before.
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    try {
      session.themeMeasurementClient({ ...CONFIG, supportedMarkets: ['US'] });
      session.selectTheme(theme(SEMIS, ['NVDA']), GEN_1);

      expect(session.startThemeAction()?.(['NVDA'])).toMatchObject({ themeId: SEMIS, reason: 'member' });
    } finally {
      setItem.mockRestore();
    }
  });

  it('keeps a first config that storage refused', async () => {
    vi.resetModules();
    const session = await import('./themeSession');
    const setItem = vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });
    try {
      session.themeMeasurementClient(CONFIG);
      expect(session.themeMeasurementClient()?.enabled).toBe(true);
    } finally {
      setItem.mockRestore();
    }
  });

  it('attributes a member only to the theme selected last, pinned at its generation', () => {
    themeMeasurementClient(CONFIG);
    selectTheme(theme(MEMORY, ['MU', '0700.HK']), GEN_1);
    selectTheme(theme(SEMIS, ['MU', 'NVDA']), GEN_1);

    expect(themeAction(['mu'])).toMatchObject({
      themeId: SEMIS, generationId: GEN_1, reason: 'member',
    });
    expect(themeAction(['0700.HK'])).toMatchObject({ themeId: SEMIS, reason: 'non_member' });
    expect(themeAction(['MU', 'NVDA']).reason).toBe('member');
    expect(themeAction(['MU', 'AAPL']).reason).toBe('non_member');
    expect(themeAction([]).reason).toBe('non_member');
    expect(themeAction(['MU']).correlationId).not.toBe(themeAction(['MU']).correlationId);
  });

  it('drops a selection left idle past the session window', () => {
    themeMeasurementClient(CONFIG);
    selectTheme(theme(MEMORY, ['MU']), GEN_1);
    vi.setSystemTime(Date.now() + 29 * MINUTE);
    expect(themeAction(['MU']).reason).toBe('member');

    vi.setSystemTime(Date.now() + 29 * MINUTE);
    recordThemeEvent('catalog_ready', 'overview', { generationId: GEN_1 });
    vi.setSystemTime(Date.now() + 29 * MINUTE);
    expect(themeAction(['MU']).reason).toBe('member');

    vi.setSystemTime(Date.now() + 31 * MINUTE);
    expect(themeAction(['MU'])).toMatchObject({ themeId: undefined, reason: 'non_member' });
  });

  it.each([
    ['measurement is off', { ...CONFIG, runtime: { ...RUNTIME, enabled: false } }],
    ['authority is legacy', { ...CONFIG, economicAuthority: false }],
    ['the themes feature is off', { ...CONFIG, themesEnabled: false }],
    ['the runtime has no measurement block', { ...CONFIG, runtime: null }],
  ])('stores and sends nothing when %s', async (_, config) => {
    themeMeasurementClient(config);
    selectTheme(theme(MEMORY, ['MU']), GEN_1);
    recordThemeEvent('entry', 'overview');

    expect(themeAction(['MU'])).toBeNull();
    expect(sessionStorage.getItem('themeMeasurement.selection.v1')).toBeNull();
    await settle();
    expect(postThemeEvents).not.toHaveBeenCalled();
  });

  it('sends events with theme fields and no symbols', async () => {
    themeMeasurementClient(CONFIG);
    recordThemeEvent('entry', 'overview');
    selectTheme(theme(MEMORY, ['MU']), GEN_1);
    recordThemeEvent('company_open', 'stock', themeAction(['MU']));
    await settle();

    const [entry, open] = sentEvents();
    expect(entry).toMatchObject({ event: 'entry', surface: 'overview' });
    expect(open).toMatchObject({
      event: 'company_open', theme_id: MEMORY, generation_id: GEN_1, reason: 'member',
    });
    expect(JSON.stringify(sentEvents())).not.toContain('MU');
  });
});
