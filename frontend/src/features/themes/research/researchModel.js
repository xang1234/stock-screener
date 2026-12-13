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

export function themePath(themeId, generationId, section = 'overview') {
  const params = new URLSearchParams();
  if (generationId) params.set('generation', generationId);
  if (section !== 'overview') params.set('section', section);
  const query = params.toString();
  return `/themes/${encodeURIComponent(themeId)}${query ? `?${query}` : ''}`;
}

export function openedFrom({ pathname, search }, label, returnState) {
  return { from: `${pathname}${search}`, fromLabel: label, returnState };
}

export function backTarget(state) {
  return state?.from
    ? { to: state.from, label: state.fromLabel, state: state.returnState }
    : { to: '/themes', label: 'Economic Themes', state: undefined };
}

const parseTimestamp = (value) => {
  const parsed = Date.parse(value);
  return Number.isNaN(parsed) ? null : parsed;
};

export function splitByDate(rows, field) {
  const dated = rows.filter((row) => row[field]);
  return {
    dated: dated.sort((left, right) => {
      const rightTime = parseTimestamp(right[field]);
      const leftTime = parseTimestamp(left[field]);
      if (rightTime !== null && leftTime !== null && rightTime !== leftTime) {
        return rightTime - leftTime;
      }
      return right[field].localeCompare(left[field]);
    }),
    undated: rows.filter((row) => !row[field]),
  };
}

export function safeHttpUrl(value) {
  try {
    const { protocol } = new URL(value);
    return protocol === 'http:' || protocol === 'https:' ? value : null;
  } catch {
    return null;
  }
}

export const formatStrength = (value) => (
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(2) : null
);

export const humanize = (code) => (
  code ? `${code.charAt(0).toUpperCase()}${code.slice(1)}`.replaceAll('_', ' ') : null
);
