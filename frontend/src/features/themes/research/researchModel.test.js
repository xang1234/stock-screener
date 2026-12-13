import { describe, expect, it } from 'vitest';
import {
  backTarget,
  formatStrength,
  openedFrom,
  parseSection,
  safeHttpUrl,
  splitByDate,
  themePath,
} from './researchModel';

describe('research model', () => {
  it('builds pinned, sectioned theme links and falls back to the overview section', () => {
    expect(themePath('theme 1', 'gen-1', 'companies')).toBe('/themes/theme%201?generation=gen-1&section=companies');
    expect(themePath('theme-1', null)).toBe('/themes/theme-1');
    expect(parseSection('evidence')).toBe('evidence');
    expect(parseSection('settings')).toBe('overview');
    expect(parseSection(null)).toBe('overview');
  });

  it('returns to the opening page, or the overview for a direct visit', () => {
    const state = openedFrom({ pathname: '/scan', search: '?symbols=0700.HK' }, 'Scan', { scrollY: 40 });
    expect(backTarget(state)).toEqual({ to: '/scan?symbols=0700.HK', label: 'Scan', state: { scrollY: 40 } });
    expect(backTarget(null)).toEqual({ to: '/themes', label: 'Economic Themes', state: undefined });
  });

  it('dates only rows with a published date, newest first including fractional seconds', () => {
    const rows = [
      { id: 'old', at: '2026-11-30T10:00:00+00:00' },
      { id: 'undated', at: null },
      { id: 'whole', at: '2026-12-01T10:00:00+00:00' },
      { id: 'fractional', at: '2026-12-01T10:00:00.100000+00:00' },
    ];
    const { dated, undated } = splitByDate(rows, 'at');
    expect(dated.map((row) => row.id)).toEqual(['fractional', 'whole', 'old']);
    expect(undated.map((row) => row.id)).toEqual(['undated']);
  });

  it.each([
    ['https://example.com/a?b=1', 'https://example.com/a?b=1'],
    ['http://example.com', 'http://example.com'],
    ['javascript:alert(1)', null],
    ['data:text/html,<script>', null],
    ['//example.com', null],
    [null, null],
  ])('allows only http(s) citation links: %s', (url, expected) => {
    expect(safeHttpUrl(url)).toBe(expected);
  });

  it('keeps a rated zero apart from a strength never rated', () => {
    expect(formatStrength(0)).toBe('0.00');
    expect(formatStrength(0.456)).toBe('0.46');
    expect(formatStrength(null)).toBeNull();
    expect(formatStrength(Number.NaN)).toBeNull();
  });
});
