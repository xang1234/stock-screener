export const EARNINGS_GRID_COLUMNS = { xs: '1fr', md: 'repeat(5, minmax(0, 1fr))' };

export const toIsoDate = (date) => {
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
};

export const utcDate = (iso) => new Date(`${iso}T00:00:00Z`);
const shortDate = (iso) => utcDate(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
export const weekLabel = (start, end) => `${shortDate(start)} – ${shortDate(end)}, ${utcDate(end).getUTCFullYear()}`;
