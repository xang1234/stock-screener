import { postThemeEvents } from '../../../api/telemetry';

export const SCHEMA_VERSION = 1;
export const WORKSPACE_STAGES = ['control', 'discovery', 'research', 'rotation', 'briefing'];
export const THEME_EVENTS = [
  'entry', 'catalog_ready', 'catalog_error', 'theme_open', 'evidence_open',
  'relationship_open', 'follow_changed', 'company_open', 'scan_submitted',
  'scan_completed', 'results_viewed', 'watchlist_added', 'action_failed', 'briefing_open',
];
export const THEME_SURFACES = ['overview', 'detail', 'scan', 'stock', 'watchlist', 'briefing'];
export const ENTRY_SURFACES = ['overview', 'detail'];
export const THEME_REASONS = [
  'member', 'non_member', 'duplicate', 'automatic', 'historical', 'followed',
  'unfollowed', 'network', 'server', 'timeout', 'rejected', 'unavailable',
];
export const OPT_OUT_KEY = 'themeMeasurement.optOut';
export const STAGE_OVERRIDE_KEY = 'themeMeasurement.stageOverride';
const SESSION_KEY = 'themeMeasurement.session.v1';
const DEVICE_KEY = 'themeMeasurement.device.v1';
const IDLE_MS = 30 * 60 * 1000;
const MAX_SESSION_MS = 4 * 60 * 60 * 1000;
const BATCH_SIZE = 20;
const MAX_QUEUED = 200;
const RETRY_DELAYS_MS = [1000, 4000];
const UUID_PATTERN = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
const isUuid = (value) => typeof value === 'string' && UUID_PATTERN.test(value);
const isCount = (max) => (value) => Number.isInteger(value) && value >= 0 && value <= max;
// Wire name and server type of each optional field. A bad value drops its own
// call, never the batch the server would otherwise reject whole.
const OPTIONAL_FIELDS = {
  generationId: ['generation_id', isUuid],
  themeId: ['theme_id', isUuid],
  market: ['market', (value) => typeof value === 'string'],
  correlationId: ['correlation_id', isUuid],
  reason: ['reason', (value) => THEME_REASONS.includes(value)],
  eligibleCount: ['eligible_count', isCount(100000)],
  durationMs: ['duration_ms', isCount(86400000)],
};

const isStage = (value) => WORKSPACE_STAGES.includes(value);
const isSession = (value) => isUuid(value?.id)
  && Number.isFinite(value.startedAt) && Number.isFinite(value.lastActivityAt);

function storageAt(name) {
  try {
    return globalThis[name] ?? null;
  } catch {
    return null; // blocked site data throws on access
  }
}

function readItem(storage, key) {
  try {
    return storage?.getItem(key) ?? null;
  } catch {
    return null;
  }
}

function writeItem(storage, key, value) {
  try {
    storage?.setItem(key, value);
    return true;
  } catch {
    return false;
  }
}

/**
 * Stable 50/50 split of devices per experiment salt (FNV-1a with a final mix). A salted
 * experiment keeps a client without a device key on control; with no salt
 * every client gets the configured stage.
 */
export function assignArm(stage, salt, deviceKey) {
  if (stage === 'control' || !salt) return stage;
  if (!deviceKey) return 'control';
  let hash = 0x811c9dc5;
  for (const char of `${salt}:${deviceKey}`) {
    hash = Math.imul(hash ^ char.charCodeAt(0), 0x01000193);
  }
  // FNV's low bit alone only flips or preserves the entire previous split.
  hash = Math.imul(hash ^ (hash >>> 16), 0x85ebca6b);
  hash = Math.imul(hash ^ (hash >>> 13), 0xc2b2ae35);
  return ((hash ^ (hash >>> 16)) & 1) === 0 ? 'control' : stage;
}

/**
 * Assigned arm and actual exposure. Treatment shows only on economic
 * authority with the themes feature on; otherwise exposure falls back to
 * control while the assignment is still recorded.
 */
export function resolveWorkspace({
  runtime, themesEnabled, economicAuthority, deviceKey = null, override = null,
}) {
  const configured = isStage(runtime?.workspace_stage) ? runtime.workspace_stage : 'control';
  const assignment = isStage(override)
    ? override
    : assignArm(configured, runtime?.experiment_salt, deviceKey);
  return { assignment, stage: themesEnabled && economicAuthority ? assignment : 'control' };
}

function clientEnvironment(runtime, env) {
  if (env.MODE === 'test' || globalThis.navigator?.webdriver) return 'test';
  if (env.DEV) return 'development';
  return runtime?.environment ?? 'production';
}

function deviceKeyFor(localStore) {
  const existing = readItem(localStore, DEVICE_KEY);
  if (isUuid(existing)) return existing;
  const created = globalThis.crypto.randomUUID();
  writeItem(localStore, DEVICE_KEY, created);
  // A key that does not read back would change on the next load.
  return readItem(localStore, DEVICE_KEY) === created ? created : null;
}


const isRetryable = (error) => {
  const status = error?.response?.status;
  return status === undefined || status === 429 || status >= 500;
};

export function createThemeMeasurement({
  runtime,
  supportedMarkets = [],
  themesEnabled = false,
  economicAuthority = false,
  send = postThemeEvents,
  sessionStore = storageAt('sessionStorage'),
  localStore = storageAt('localStorage'),
  now = Date.now,
  wait = (ms) => new Promise((resolve) => { setTimeout(resolve, ms); }),
  env = import.meta.env,
} = {}) {
  const environment = clientEnvironment(runtime, env);
  // randomUUID exists only in secure contexts (https, localhost).
  const canIdentify = typeof globalThis.crypto?.randomUUID === 'function';
  const optedOut = globalThis.navigator?.globalPrivacyControl === true
    || readItem(localStore, OPT_OUT_KEY) === '1';
  const deviceKey = runtime?.device_keys_allowed && !optedOut && canIdentify
    ? deviceKeyFor(localStore)
    : null;
  const { assignment, stage } = resolveWorkspace({
    runtime,
    themesEnabled,
    economicAuthority,
    deviceKey,
    override: environment === 'production' ? null : readItem(localStore, STAGE_OVERRIDE_KEY),
  });
  let enabled = Boolean(runtime?.enabled) && themesEnabled && economicAuthority && !optedOut
    && canIdentify;
  let memorySession = null;
  // After a failed write the stored session is stale, so memory is authoritative.
  let sessionStored = true;
  let flushing = null;
  const queue = [];

  const readSession = () => {
    if (sessionStored) {
      try {
        const stored = JSON.parse(readItem(sessionStore, SESSION_KEY));
        if (isSession(stored)) return stored;
      } catch {
        // unreadable: fall back to this tab's memory
      }
    }
    return memorySession;
  };
  const saveSession = (session) => {
    memorySession = session;
    sessionStored = writeItem(sessionStore, SESSION_KEY, JSON.stringify(session));
  };
  const isLive = (session, at) => (
    at - session.lastActivityAt <= IDLE_MS && at - session.startedAt <= MAX_SESSION_MS
  );

  function enqueue(event, surface, fields, sessionId, at) {
    const payload = {
      schema_version: SCHEMA_VERSION,
      event_id: globalThis.crypto.randomUUID(),
      session_id: sessionId,
      occurred_at: new Date(at).toISOString(),
      event,
      surface,
      assignment,
      stage,
      release: runtime?.release ?? 'unknown',
      environment,
    };
    if (deviceKey) payload.device_key = deviceKey;
    for (const [name, [key]] of Object.entries(OPTIONAL_FIELDS)) {
      if (fields[name] != null) payload[key] = fields[name];
    }
    queue.push(payload);
    if (queue.length > MAX_QUEUED) queue.shift();
    queueMicrotask(flush);
  }

  /** Whether the event was queued: an entry into a live session is not. */
  function record(event, surface, fields = {}) {
    if (!enabled || !THEME_EVENTS.includes(event) || !THEME_SURFACES.includes(surface)) return false;
    if (event === 'entry' && !ENTRY_SURFACES.includes(surface)) return false;
    if (fields.market != null && !supportedMarkets.includes(fields.market)) return false;
    const invalid = ([name, [, valid]]) => fields[name] != null && !valid(fields[name]);
    if (Object.entries(OPTIONAL_FIELDS).some(invalid)) return false;
    const at = now();
    const session = readSession();
    const live = Boolean(session) && isLive(session, at);
    if (event === 'entry') {
      if (globalThis.document?.visibilityState === 'hidden') return false; // prefetch
      // A refresh of an entered session sends nothing, so it must not move the
      // idle clock the report rebuilds from sent events.
      if (live) return false;
      const started = { id: globalThis.crypto.randomUUID(), startedAt: at, lastActivityAt: at };
      saveSession(started);
      enqueue(event, surface, fields, started.id, at);
      return true;
    }
    if (!session) return false;
    // Strictly increasing within a live session, even across a refresh, so
    // the report reads same-millisecond calls in the order they were made.
    const stamped = live ? Math.max(at, session.lastActivityAt + 1) : at;
    if (live) saveSession({ ...session, lastActivityAt: stamped });
    enqueue(event, surface, fields, session.id, stamped);
    return true;
  }

  async function sendWithRetry(batch) {
    for (let attempt = 0; ; attempt += 1) {
      try {
        const result = await send(batch);
        if (result?.status === 'disabled' || result?.status === 'opted_out') {
          enabled = false;
          queue.length = 0;
        }
        return;
      } catch (error) {
        if (!isRetryable(error) || attempt >= RETRY_DELAYS_MS.length) return;
        await wait(RETRY_DELAYS_MS[attempt]);
      }
    }
  }

  function flush() {
    if (!flushing) {
      flushing = (async () => {
        while (queue.length) await sendWithRetry(queue.splice(0, BATCH_SIZE));
      })().finally(() => {
        flushing = null;
        if (queue.length) flush(); // queued after the drain loop ended
      });
    }
    return flushing;
  }

  return {
    get enabled() { return enabled; },
    assignment,
    stage,
    environment,
    record,
    flush,
  };
}
