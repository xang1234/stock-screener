import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  OPT_OUT_KEY,
  STAGE_OVERRIDE_KEY,
  assignArm,
  createThemeMeasurement,
  resolveWorkspace,
} from './themeMeasurement';

const RUNTIME = {
  enabled: true,
  workspace_stage: 'control',
  schema_version: 1,
  environment: 'production',
  release: '147c2705',
  device_keys_allowed: false,
  experiment_salt: null,
};
const PRODUCTION = { MODE: 'production', DEV: false };
const MINUTE = 60 * 1000;
const THEME = '20000000-0000-4000-8000-000000000001';
const OTHER_THEME = '20000000-0000-4000-8000-000000000002';

class MemoryStorage {
  constructor() { this.items = new Map(); }
  getItem(key) { return this.items.has(key) ? this.items.get(key) : null; }
  setItem(key, value) { this.items.set(key, String(value)); }
}

// Stays readable once full, like an exhausted quota.
class FullStorage extends MemoryStorage {
  full = false;
  setItem(key, value) {
    if (this.full) throw new DOMException('full', 'QuotaExceededError');
    super.setItem(key, value);
  }
}

const blockedStorage = {
  getItem() { throw new Error('blocked'); },
  setItem() { throw new Error('blocked'); },
};
// Accepts writes but never keeps them.
const forgetfulStorage = { getItem() { return null; }, setItem() {} };
const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
const SALTED = { ...RUNTIME, workspace_stage: 'discovery', experiment_salt: 'cohort-1' };

function setup({ runtime = RUNTIME, send, clock = { t: Date.UTC(2026, 11, 1, 9) }, ...rest } = {}) {
  const sent = [];
  const delays = [];
  const measurement = createThemeMeasurement({
    runtime,
    supportedMarkets: ['US', 'HK'],
    themesEnabled: true,
    economicAuthority: true,
    send: send ?? (async (batch) => { sent.push(batch); return { status: 'stored' }; }),
    sessionStore: new MemoryStorage(),
    localStore: new MemoryStorage(),
    now: () => clock.t,
    wait: async (ms) => { delays.push(ms); },
    env: PRODUCTION,
    ...rest,
  });
  return { measurement, sent, delays, clock };
}

const settle = async (measurement) => {
  await Promise.resolve();
  await measurement.flush();
  await measurement.flush();
};

describe('createThemeMeasurement', () => {
  beforeEach(() => {
    vi.stubGlobal('navigator', { ...globalThis.navigator, webdriver: false, globalPrivacyControl: false });
  });
  afterEach(() => vi.unstubAllGlobals());

  it('sends only allowlisted snake_case fields', async () => {
    const { measurement, sent } = setup();

    measurement.record('entry', 'overview');
    measurement.record('company_open', 'stock', {
      themeId: THEME, market: 'HK', reason: 'member', symbol: 'NVDA', url: 'https://x.test',
    });
    await settle(measurement);

    expect(sent).toHaveLength(1);
    const [entry, open] = sent[0];
    expect(Object.keys(open).sort()).toEqual([
      'assignment', 'environment', 'event', 'event_id', 'market', 'occurred_at', 'reason',
      'release', 'schema_version', 'session_id', 'stage', 'surface', 'theme_id',
    ]);
    expect(open).toMatchObject({
      schema_version: 1, event: 'company_open', surface: 'stock', assignment: 'control',
      stage: 'control', release: '147c2705', environment: 'production', theme_id: THEME,
      market: 'HK', reason: 'member', occurred_at: '2026-12-01T09:00:00.001Z',
    });
    expect(open.session_id).toBe(entry.session_id);
    expect(JSON.stringify(sent)).not.toMatch(/NVDA|https/);
  });

  it.each([
    ['measurement off', { runtime: { ...RUNTIME, enabled: false } }],
    ['themes feature off', { themesEnabled: false }],
    ['legacy authority', { economicAuthority: false }],
    ['missing runtime payload', { runtime: null }],
  ])('sends nothing with %s', async (_label, overrides) => {
    const { measurement, sent } = setup(overrides);

    measurement.record('entry', 'overview');
    await settle(measurement);

    expect(measurement.enabled).toBe(false);
    expect(sent).toEqual([]);
  });

  it('sends nothing for an opted-out client', async () => {
    const localStore = new MemoryStorage();
    localStore.setItem(OPT_OUT_KEY, '1');
    const optedOut = setup({ localStore });
    vi.stubGlobal('navigator', { webdriver: false, globalPrivacyControl: true });
    const gpc = setup();

    for (const { measurement } of [optedOut, gpc]) {
      measurement.record('entry', 'overview');
      await settle(measurement);
    }

    expect(optedOut.sent).toEqual([]);
    expect(gpc.sent).toEqual([]);
  });

  it('turns itself off without throwing outside a secure context', async () => {
    vi.stubGlobal('crypto', {});
    const { measurement, sent } = setup({ runtime: { ...RUNTIME, device_keys_allowed: true } });

    expect(() => measurement.record('entry', 'overview')).not.toThrow();
    await settle(measurement);

    expect(measurement.enabled).toBe(false);
    expect(sent).toEqual([]);
  });

  it('labels automated and dev traffic so production excludes it', () => {
    vi.stubGlobal('navigator', { webdriver: true });
    expect(setup().measurement.environment).toBe('test');
    vi.stubGlobal('navigator', { webdriver: false });
    expect(setup({ env: { MODE: 'development', DEV: true } }).measurement.environment).toBe('development');
  });

  it('batches at most 20 events per request', async () => {
    const { measurement, sent } = setup();

    measurement.record('entry', 'overview');
    for (let i = 0; i < 44; i += 1) measurement.record('theme_open', 'overview', { themeId: THEME });
    await settle(measurement);

    expect(sent.map((batch) => batch.length)).toEqual([20, 20, 5]);
    expect(new Set(sent.flat().map((event) => event.event_id)).size).toBe(45);
  });

  it('keeps one session per tab and starts a new one after 30 idle minutes', async () => {
    const { measurement, sent, clock } = setup();

    measurement.record('entry', 'overview');
    clock.t += 5 * MINUTE;
    measurement.record('entry', 'detail', { themeId: THEME }); // refresh: already entered
    measurement.record('theme_open', 'overview', { themeId: THEME });
    clock.t += 31 * MINUTE;
    measurement.record('scan_completed', 'scan'); // late: keeps the old session
    measurement.record('entry', 'overview');
    await settle(measurement);

    const events = sent.flat();
    expect(events.map((event) => event.event)).toEqual(['entry', 'theme_open', 'scan_completed', 'entry']);
    expect(events[2].session_id).toBe(events[0].session_id);
    expect(events[3].session_id).not.toBe(events[0].session_id);
  });

  it('ends a session after 4 hours even when active', async () => {
    const { measurement, sent, clock } = setup();

    measurement.record('entry', 'overview');
    for (let i = 0; i < 10; i += 1) { // 4h10 of activity, never 30 idle minutes
      clock.t += 25 * MINUTE;
      measurement.record('evidence_open', 'detail');
    }
    measurement.record('entry', 'overview');
    await settle(measurement);

    const entries = sent.flat().filter((event) => event.event === 'entry');
    expect(entries).toHaveLength(2);
    expect(entries[1].session_id).not.toBe(entries[0].session_id);
  });

  it('does not let a suppressed refresh entry extend the idle clock', async () => {
    const { measurement, sent, clock } = setup();

    measurement.record('entry', 'overview');
    clock.t += 25 * MINUTE;
    measurement.record('entry', 'overview'); // refresh: sends nothing
    clock.t += 25 * MINUTE;
    measurement.record('entry', 'overview'); // 50 idle minutes in what was sent
    await settle(measurement);

    const entries = sent.flat();
    expect(entries.map((event) => event.event)).toEqual(['entry', 'entry']);
    expect(entries[1].session_id).not.toBe(entries[0].session_id);
  });

  it('keeps same-millisecond calls in order, across a refresh', async () => {
    const sessionStore = new MemoryStorage();
    const first = setup({ sessionStore });

    first.measurement.record('entry', 'detail', { themeId: THEME });
    first.measurement.record('company_open', 'stock', { themeId: THEME, reason: 'member' });
    first.measurement.record('theme_open', 'overview', { themeId: OTHER_THEME });
    const reloaded = setup({ sessionStore, clock: first.clock }); // same millisecond
    reloaded.measurement.record('entry', 'overview');
    reloaded.measurement.record('evidence_open', 'detail');
    await settle(first.measurement);
    await settle(reloaded.measurement);

    const events = [...first.sent.flat(), ...reloaded.sent.flat()];
    expect(events.map((event) => [event.event, event.occurred_at])).toEqual([
      ['entry', '2026-12-01T09:00:00.000Z'],
      ['company_open', '2026-12-01T09:00:00.001Z'],
      ['theme_open', '2026-12-01T09:00:00.002Z'],
      ['evidence_open', '2026-12-01T09:00:00.003Z'],
    ]);
    expect(new Set(events.map((event) => event.session_id)).size).toBe(1);
  });

  it('keeps the current session when storage stops accepting writes', async () => {
    const sessionStore = new FullStorage();
    const { measurement, sent, clock } = setup({ sessionStore });

    measurement.record('entry', 'overview');
    sessionStore.full = true;
    clock.t += 31 * MINUTE;
    measurement.record('entry', 'overview'); // the stored session has expired
    measurement.record('theme_open', 'overview', { themeId: THEME });
    await settle(measurement);

    const [expired, entry, open] = sent.flat();
    expect(entry.session_id).not.toBe(expired.session_id);
    expect(open.session_id).toBe(entry.session_id);
  });

  it('rejects an off-route entry before it can start a session', async () => {
    const { measurement, sent } = setup();

    measurement.record('entry', 'scan');
    measurement.record('theme_open', 'overview', { themeId: THEME });
    measurement.record('entry', 'detail', { themeId: THEME });
    measurement.record('evidence_open', 'detail');
    await settle(measurement);

    expect(sent.flat().map((event) => [event.event, event.surface])).toEqual([
      ['entry', 'detail'], ['evidence_open', 'detail'],
    ]);
  });

  it('starts a fresh session when the stored one is corrupt', async () => {
    const sessionStore = new MemoryStorage();
    const at = Date.UTC(2026, 11, 1, 9);
    sessionStore.setItem(
      'themeMeasurement.session.v1',
      JSON.stringify({ id: 'tampered', startedAt: at, lastActivityAt: at }),
    );
    const { measurement, sent } = setup({ sessionStore });

    measurement.record('theme_open', 'overview', { themeId: THEME });
    measurement.record('entry', 'overview');
    await settle(measurement);

    expect(sent.flat().map((event) => event.event)).toEqual(['entry']);
    expect(sent[0][0].session_id).toMatch(UUID);
  });

  it('ignores hidden prefetch entries and events with no session', async () => {
    const { measurement, sent } = setup();
    vi.stubGlobal('document', { visibilityState: 'hidden' });

    measurement.record('entry', 'overview');
    measurement.record('theme_open', 'overview', { themeId: THEME });
    await settle(measurement);

    expect(sent).toEqual([]);
  });

  it('drops an invalid call without losing the rest of the batch', async () => {
    const { measurement, sent } = setup();

    measurement.record('entry', 'overview');
    measurement.record('company_open', 'stock', { market: 'NVDA' });
    measurement.record('page_view', 'overview');
    measurement.record('company_open', 'chart');
    measurement.record('company_open', 'stock', { reason: 'bought NVDA' });
    measurement.record('theme_open', 'overview', { themeId: 'AI chips' });
    measurement.record('scan_submitted', 'scan', { eligibleCount: -1 });
    measurement.record('scan_completed', 'scan', { durationMs: 1.5 });
    measurement.record('catalog_ready', 'overview');
    await settle(measurement);

    expect(sent.flat().map((event) => event.event)).toEqual(['entry', 'catalog_ready']);
  });

  it('retries network and server failures a bounded number of times', async () => {
    const failures = [new Error('offline'), { response: { status: 503 } }];
    const calls = [];
    const send = async (batch) => {
      calls.push(batch);
      if (failures.length) throw failures.shift();
      return { status: 'stored' };
    };
    const { measurement, delays } = setup({ send });

    measurement.record('entry', 'overview');
    await settle(measurement);

    expect(calls).toHaveLength(3);
    expect(delays).toEqual([1000, 4000]);
  });

  it('drops a batch after the last retry or a client error, never throwing', async () => {
    const attempts = async (statuses) => {
      let calls = 0;
      const { measurement } = setup({
        send: async () => { calls += 1; throw { response: { status: statuses[calls - 1] } }; },
      });
      measurement.record('entry', 'overview');
      await expect(settle(measurement)).resolves.toBeUndefined();
      return calls;
    };

    expect(await attempts([500, 422, 500])).toBe(2);
    expect(await attempts([500, 429, 502, 500])).toBe(3);
  });

  it('stops sending when the server reports measurement disabled', async () => {
    const calls = [];
    const { measurement } = setup({ send: async (batch) => { calls.push(batch); return { status: 'disabled' }; } });

    measurement.record('entry', 'overview');
    await settle(measurement);
    measurement.record('theme_open', 'overview', { themeId: THEME });
    await settle(measurement);

    expect(calls).toHaveLength(1);
    expect(measurement.enabled).toBe(false);
  });

  it('works in memory when storage is blocked', async () => {
    const { measurement, sent } = setup({ sessionStore: blockedStorage, localStore: blockedStorage });

    measurement.record('entry', 'overview');
    measurement.record('theme_open', 'overview', { themeId: THEME });
    await settle(measurement);

    const events = sent.flat();
    expect(events).toHaveLength(2);
    expect(events[1].session_id).toBe(events[0].session_id);
  });

  it('keeps a device key only when the deployment allows it', async () => {
    const localStore = new MemoryStorage();
    const allowed = { ...RUNTIME, device_keys_allowed: true };
    const first = setup({ runtime: allowed, localStore });
    const second = setup({ runtime: allowed, localStore });
    const disallowed = setup({ localStore });

    for (const { measurement } of [first, second, disallowed]) {
      measurement.record('entry', 'overview');
      await settle(measurement);
    }

    const [a, b, c] = [first, second, disallowed].map(({ sent }) => sent[0][0]);
    expect(a.device_key).toMatch(UUID);
    expect(b.device_key).toBe(a.device_key);
    expect(c).not.toHaveProperty('device_key');
  });

  it('replaces an invalid stored device key before sending it', async () => {
    const localStore = new MemoryStorage();
    localStore.setItem('themeMeasurement.device.v1', 'not-a-uuid');
    const { measurement, sent } = setup({
      runtime: { ...RUNTIME, device_keys_allowed: true }, localStore,
    });

    measurement.record('entry', 'overview');
    await settle(measurement);

    expect(sent[0][0].device_key).toMatch(UUID);
    expect(localStore.getItem('themeMeasurement.device.v1')).toBe(sent[0][0].device_key);
  });

  it('keeps a salted experiment on control without a stable device key', () => {
    const keyed = { ...SALTED, device_keys_allowed: true };
    const clients = [
      setup({ runtime: SALTED }), // deployment disallows device keys
      setup({ runtime: keyed, localStore: blockedStorage }),
      setup({ runtime: keyed, localStore: forgetfulStorage }),
    ];
    vi.stubGlobal('navigator', { webdriver: false, globalPrivacyControl: true });
    clients.push(setup({ runtime: keyed })); // opted out

    for (const { measurement } of clients) {
      expect([measurement.assignment, measurement.stage]).toEqual(['control', 'control']);
    }
  });

  it('keeps the configured stage for every client when no salt is set', () => {
    const { measurement } = setup({ runtime: { ...RUNTIME, workspace_stage: 'discovery' } });

    expect([measurement.assignment, measurement.stage]).toEqual(['discovery', 'discovery']);
  });
});

describe('workspace assignment', () => {
  it('splits devices about evenly and keeps each device sticky', () => {
    const keys = Array.from({ length: 2000 }, (_, i) => `device-${i}`);
    const arms = keys.map((key) => assignArm('discovery', 'cohort-1', key));
    const treated = arms.filter((arm) => arm === 'discovery').length;

    const reassigned = keys.filter((key, i) =>
      assignArm('discovery', 'cohort-2', key) !== arms[i]).length;
    expect(reassigned / keys.length).toBeGreaterThan(0.45);
    expect(reassigned / keys.length).toBeLessThan(0.55);
    expect(treated / keys.length).toBeGreaterThan(0.45);
    expect(treated / keys.length).toBeLessThan(0.55);
    expect(keys.map((key) => assignArm('discovery', 'cohort-1', key))).toEqual(arms);
    expect(assignArm('discovery', null, 'device-1')).toBe('discovery');
    expect(assignArm('discovery', null, null)).toBe('discovery');
    expect(assignArm('discovery', 'cohort-1', null)).toBe('control');
    expect(assignArm('control', 'cohort-1', 'device-1')).toBe('control');
  });

  it('records assignment and exposure separately', () => {
    const runtime = { workspace_stage: 'discovery' };

    expect(resolveWorkspace({ runtime, themesEnabled: true, economicAuthority: false }))
      .toEqual({ assignment: 'discovery', stage: 'control' });
    expect(resolveWorkspace({ runtime: { workspace_stage: 'bogus' }, themesEnabled: true, economicAuthority: true }))
      .toEqual({ assignment: 'control', stage: 'control' });
    expect(resolveWorkspace({ runtime: undefined, themesEnabled: true, economicAuthority: true }))
      .toEqual({ assignment: 'control', stage: 'control' });
  });

  it('honours a local stage override outside production only', () => {
    const localStore = new MemoryStorage();
    localStore.setItem(STAGE_OVERRIDE_KEY, 'research');
    const base = {
      runtime: RUNTIME, themesEnabled: true, economicAuthority: true,
      localStore, sessionStore: new MemoryStorage(), send: async () => ({}),
    };

    expect(createThemeMeasurement({ ...base, env: PRODUCTION }).stage).toBe('control');
    expect(createThemeMeasurement({ ...base, env: { MODE: 'development', DEV: true } }).stage).toBe('research');
  });
});
