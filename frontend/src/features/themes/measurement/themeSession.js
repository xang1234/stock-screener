import { useMemo, useSyncExternalStore } from 'react';
import { useRuntime } from '../../../contexts/RuntimeContext';
import { createThemeMeasurement } from './themeMeasurement';

// Tab-scoped, like the measurement session: same-tab navigation and reloads
// keep them, a new tab starts without.
const CONFIG_KEY = 'themeMeasurement.client.v1';
const SELECTION_KEY = 'themeMeasurement.selection.v1';
// The session rules: a selection idle for 30 minutes, or older than 4 hours,
// no longer attributes actions.
const IDLE_MS = 30 * 60 * 1000;
const MAX_MS = 4 * 60 * 60 * 1000;

const memory = {};
// Keys whose last write storage refused: what it holds for them is stale.
const unsaved = new Set();
let client = null;
let clientKey = null;

function read(key) {
  if (unsaved.has(key)) return memory[key] ?? null;
  try {
    return JSON.parse(globalThis.sessionStorage.getItem(key));
  } catch {
    return memory[key] ?? null; // blocked storage: this page load only
  }
}

function write(key, value) {
  memory[key] = value;
  try {
    globalThis.sessionStorage.setItem(key, JSON.stringify(value));
    unsaved.delete(key);
  } catch {
    unsaved.add(key); // a full or blocked store keeps the in-memory copy
  }
}

const symbolKey = (symbol) => String(symbol).trim().toUpperCase();

/**
 * The tab's one measurement client. A page passes its runtime config and the
 * client is rebuilt when that changes; without a config (API modules, pages
 * that cannot see the catalog) the tab's last config is reused.
 */
export function themeMeasurementClient(config) {
  const stored = read(CONFIG_KEY);
  const next = config ?? stored;
  if (!next) return null;
  const key = JSON.stringify(next);
  if (key !== clientKey || !stored) {
    client = createThemeMeasurement(next);
    clientKey = key;
  }
  if (config) write(CONFIG_KEY, config);
  return client;
}

/**
 * Configures the tab's client from RuntimeContext. Only the themes page sees
 * the catalog's authority; other pages pass nothing and keep the authority
 * the tab last saw.
 */
export function useThemeMeasurement(economicAuthority) {
  const { capabilities, features, supportedMarkets } = useRuntime();
  const runtime = capabilities?.theme_measurement ?? null;
  const themesEnabled = Boolean(features?.themes);
  const authority = economicAuthority ?? Boolean(read(CONFIG_KEY)?.economicAuthority);
  return useMemo(() => themeMeasurementClient({
    runtime,
    supportedMarkets: supportedMarkets ?? [],
    themesEnabled,
    economicAuthority: authority,
  }), [authority, runtime, supportedMarkets, themesEnabled]);
}

const enabledClient = () => {
  const current = themeMeasurementClient();
  return current?.enabled ? current : null;
};

function liveSelection(now) {
  const selection = read(SELECTION_KEY);
  if (
    !Array.isArray(selection?.members)
    || !(now - selection.activeAt <= IDLE_MS && now - selection.selectedAt <= MAX_MS)
  ) {
    return null;
  }
  return selection;
}

function touchSelection(now) {
  const selection = liveSelection(now);
  if (selection) write(SELECTION_KEY, { ...selection, activeAt: now });
}

/**
 * Records an event; any event but an entry keeps the selection alive. False
 * when measurement is off, so a caller can retry once it is on.
 */
export function recordThemeEvent(event, surface, fields = {}) {
  const measurement = enabledClient();
  if (!measurement) return false;
  measurement.record(event, surface, fields);
  if (event !== 'entry') touchSelection(Date.now());
  return true;
}

/** Pins an explicit theme selection to its members at `generationId`. */
export function selectTheme(theme, generationId) {
  if (!enabledClient()) return;
  const now = Date.now();
  const members = (theme.constituents ?? [])
    .map((row) => row.canonical_symbol)
    .filter(Boolean)
    .map(symbolKey);
  write(SELECTION_KEY, {
    themeId: theme.economic_theme_id,
    generationId,
    members: [...new Set(members)],
    selectedAt: now,
    activeAt: now,
  });
}

const isSelected = (selection, themeId, generationId) => (
  selection?.themeId === themeId && selection.generationId === generationId
);

/**
 * Selects a theme whose research opened. The report counts actions on a
 * theme only after its session opened it, so a new session enters on the
 * theme and a live one records the open, unless the theme is already selected
 * (the overview recorded the open, or the page reloaded). False while
 * measurement is off, so a caller can retry once it is on.
 */
export function openTheme(theme, generationId) {
  const measurement = enabledClient();
  if (!measurement) return false;
  const fields = { themeId: theme.economic_theme_id, generationId };
  if (
    !measurement.record('entry', 'detail', fields)
    && !isSelected(liveSelection(Date.now()), fields.themeId, generationId)
  ) {
    recordThemeEvent('theme_open', 'detail', fields);
  }
  selectTheme(theme, generationId);
  return true;
}

/** Drops the selection unless it is `themeId` at `generationId`. */
export function clearThemeSelectionExcept(themeId, generationId) {
  if (isSelected(read(SELECTION_KEY), themeId, generationId)) return;
  memory[SELECTION_KEY] = null;
  try {
    globalThis.sessionStorage.removeItem(SELECTION_KEY);
    unsaved.delete(SELECTION_KEY);
  } catch {
    unsaved.add(SELECTION_KEY); // blocked storage: the in-memory null holds
  }
}

/**
 * Starts an explicit action: snapshots the selection so a later one cannot
 * change the attribution, and returns `attribute(symbols)`, the event fields
 * for some of the action's symbols (member when every one belongs to the
 * selected theme). Null while measurement is off.
 */
export function startThemeAction() {
  if (!enabledClient()) return null;
  const now = Date.now();
  const selection = liveSelection(now);
  if (selection) write(SELECTION_KEY, { ...selection, activeAt: now });
  const members = new Set(selection?.members);
  const correlationId = globalThis.crypto.randomUUID();
  return (symbols) => ({
    themeId: selection?.themeId,
    generationId: selection?.generationId,
    reason: symbols.length > 0 && symbols.every((symbol) => members.has(symbolKey(symbol)))
      ? 'member'
      : 'non_member',
    correlationId,
  });
}

/** Failure reason of an API error. */
export function failureReason(error) {
  const status = error?.response?.status;
  if (status === undefined) return error?.code === 'ECONNABORTED' ? 'timeout' : 'network';
  return status >= 500 ? 'server' : 'rejected';
}

const subscribeVisibility = (onChange) => {
  document.addEventListener('visibilitychange', onChange);
  return () => document.removeEventListener('visibilitychange', onChange);
};

/** Whether the page is visible; hidden prefetches and background tabs are not. */
export function useDocumentVisible() {
  return useSyncExternalStore(
    subscribeVisibility,
    () => document.visibilityState !== 'hidden',
    () => true,
  );
}
