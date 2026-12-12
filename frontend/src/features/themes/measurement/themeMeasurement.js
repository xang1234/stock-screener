/**
 * Economic theme measurement client.
 *
 * `record()` never blocks or throws. Events queue in memory and flush in
 * batches of up to 20 with bounded retry. Only allowlisted typed fields leave
 * the browser, so a caller cannot send symbols, URLs or free text.
 *
 * A tab session starts at the first visible `entry`, survives same-tab
 * navigation and refresh (sessionStorage), and expires after 30 idle minutes
 * or 4 hours. Events after expiry keep the old session ID so the report can
 * count them as late instead of reviving the session.
 */

export const SCHEMA_VERSION = 1;
export const WORKSPACE_STAGES = ['control', 'discovery', 'research', 'rotation', 'briefing'];
export const THEME_EVENTS = [
  'entry', 'catalog_ready', 'catalog_error', 'theme_open', 'evidence_open',
  'relationship_open', 'follow_changed', 'company_open', 'scan_submitted',
  'scan_completed', 'results_viewed', 'watchlist_added', 'action_failed', 'briefing_open',
];
export const THEME_SURFACES = ['overview', 'detail', 'scan', 'stock', 'watchlist', 'briefing'];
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
const OPTIONAL_FIELDS = {
  generationId: 'generation_id',
  themeId: 'theme_id',
  market: 'market',
  correlationId: 'correlation_id',
  reason: 'reason',
  eligibleCount: 'eligible_count',
  durationMs: 'duration_ms',
};

const isStage = (value) => WORKSPACE_STAGES.includes(value);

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

/** Stable 50/50 split of devices per experiment salt (FNV-1a). */
export function assignArm(stage, salt, deviceKey) {
  if (stage === 'control' || !salt || !deviceKey) return stage;
  let hash = 0x811c9dc5;
  for (const char of `${salt}:${deviceKey}`) {
    hash = Math.imul(hash ^ char.charCodeAt(0), 0x01000193);
  }
  return (hash >>> 0) % 2 === 0 ? 'control' : stage;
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
  // Automated browsers and test runs never count as production traffic.
  if (env.MODE === 'test' || globalThis.navigator?.webdriver) return 'test';
  if (env.DEV) return 'development';
  return runtime?.environment ?? 'production';
}

function deviceKeyFor(localStore) {
  const existing = readItem(localStore, DEVICE_KEY);
  if (existing) return existing;
  const created = globalThis.crypto.randomUUID();
  // Without persistent storage there is no stable device, so no key.
  return writeItem(localStore, DEVICE_KEY, created) ? created : null;
}

async function defaultSend(events) {
  // Loaded on use so axios stays out of bundles that never measure.
  const { postThemeEvents } = await import('../../../api/telemetry');
  return postThemeEvents(events);
}

const isRetryable = (error) => {
  const status = error?.response?.status;
  return status === undefined || status === 429 || status >= 500;
};

export function createThemeMeasurement({
  runtime,
  themesEnabled = false,
  economicAuthority = false,
  send = defaultSend,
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
  let flushing = null;
  const queue = [];

  const readSession = () => {
    try {
      return JSON.parse(readItem(sessionStore, SESSION_KEY)) ?? memorySession;
    } catch {
      return memorySession;
    }
  };
  const saveSession = (session) => {
    memorySession = session;
    writeItem(sessionStore, SESSION_KEY, JSON.stringify(session));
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
    for (const [name, key] of Object.entries(OPTIONAL_FIELDS)) {
      if (fields[name] !== undefined && fields[name] !== null) payload[key] = fields[name];
    }
    queue.push(payload);
    if (queue.length > MAX_QUEUED) queue.shift();
    queueMicrotask(flush);
  }

  function record(event, surface, fields = {}) {
    if (!enabled || !THEME_EVENTS.includes(event) || !THEME_SURFACES.includes(surface)) return;
    // One invalid value would get the whole batch rejected, so drop it here.
    if (fields.reason != null && !THEME_REASONS.includes(fields.reason)) return;
    const at = now();
    const session = readSession();
    const live = Boolean(session) && isLive(session, at);
    if (event === 'entry') {
      if (globalThis.document?.visibilityState === 'hidden') return; // prefetch
      if (live) {
        saveSession({ ...session, lastActivityAt: at }); // refresh, already entered
        return;
      }
      const started = { id: globalThis.crypto.randomUUID(), startedAt: at, lastActivityAt: at };
      saveSession(started);
      enqueue(event, surface, fields, started.id, at);
      return;
    }
    if (!session) return;
    if (live) saveSession({ ...session, lastActivityAt: at });
    enqueue(event, surface, fields, session.id, at);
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
        // Advisory data: after bounded retry the batch is dropped, never surfaced.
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
