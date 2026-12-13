export const SECTIONS = [
  { key: 'overview', label: 'Overview' },
  { key: 'companies', label: 'Companies' },
  { key: 'developments', label: 'Developments' },
  { key: 'evidence', label: 'Evidence' },
  { key: 'relationships', label: 'Relationships' },
];

export const parseSection = (value) => (
  SECTIONS.some(({ key }) => key === value) ? value : 'overview'
);

/** The research page of a theme, pinned to `generationId` when given. */
export function themePath(themeId, generationId, section = 'overview') {
  const params = new URLSearchParams();
  if (generationId) params.set('generation', generationId);
  if (section !== 'overview') params.set('section', section);
  const query = params.toString();
  return `/themes/${encodeURIComponent(themeId)}${query ? `?${query}` : ''}`;
}

/**
 * Navigation state for opening a theme from `location`: the detail page's
 * Back link returns to that exact URL, handing `returnState` back.
 */
export function openedFrom({ pathname, search }, label, returnState) {
  return { from: `${pathname}${search}`, fromLabel: label, returnState };
}

/** Where the detail page's Back link goes; a direct visit goes to the overview. */
export function backTarget(state) {
  return state?.from
    ? { to: state.from, label: state.fromLabel, state: state.returnState }
    : { to: '/themes', label: 'Economic Themes', state: undefined };
}

/**
 * Rows the publication dates, newest first, apart from the undated rest. A
 * date is shown only where the API proved one.
 */
export function splitByDate(rows, field) {
  const dated = rows.filter((row) => row[field]);
  return {
    // UTC ISO strings from the API order as text.
    dated: dated.sort((left, right) => right[field].localeCompare(left[field])),
    undated: rows.filter((row) => !row[field]),
  };
}

/** The API allowlists citation links; an href is still re-checked here. */
export function safeHttpUrl(value) {
  try {
    const { protocol } = new URL(value);
    return protocol === 'http:' || protocol === 'https:' ? value : null;
  } catch {
    return null;
  }
}

/** A rated strength, zero included; null when the claim was never rated. */
export const formatStrength = (value) => (
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(2) : null
);

export const humanize = (code) => (
  code ? `${code.charAt(0).toUpperCase()}${code.slice(1)}`.replaceAll('_', ' ') : null
);
