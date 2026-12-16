import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { renderWithProviders } from '../../../test/renderWithProviders';
import RotationView from './RotationView';
import {
  change, rotationPayload, rotationTheme, trailPoint,
} from './rotationFixtures';

const api = vi.hoisted(() => ({ getEconomicThemeRotation: vi.fn() }));
vi.mock('../../../api/economicThemes', () => api);

const QUERY = { q: '', lifecycle: '', category: '', market: '', lens: 'trending', sort: 'lead', dir: 'asc', page: 1 };

const catalogFor = (themes) => ({
  generation_id: 'generation-1',
  published_at: '2026-12-12T14:30:00+00:00',
  market: 'US',
  ranking_cohorts: {},
  themes: themes.map((theme) => ({ economic_theme_id: theme.economic_theme_id, display_name: theme.display_name })),
});

function renderView(themes, { payload = rotationPayload(themes), query = QUERY, ...props } = {}) {
  if (payload instanceof Error) api.getEconomicThemeRotation.mockRejectedValueOnce(payload);
  else api.getEconomicThemeRotation.mockResolvedValue(payload);
  const handlers = { onOpenTheme: vi.fn(), onResetFilters: vi.fn() };
  const view = renderWithProviders(
    <RotationView catalog={catalogFor(themes)} query={query} market="US" {...handlers} {...props} />,
  );
  return { ...view, ...handlers };
}

const apiError = (code) => Object.assign(new Error(code), { response: { status: 404, data: { detail: { code } } } });
const table = () => screen.getByRole('table', { name: 'Theme rotation' });
const bodyRows = () => within(table()).getAllByRole('row').slice(1);

const SPLIT = rotationTheme('a', {
  fund: { p: 80, d7: 4 },
  tech: { p: 30, d7: -12 },
  news: { p: 60, d7: change(15, { rank_change: 3, baseline_rank: 6 }), rank: 3 },
  members: 12,
  trail: [trailPoint(1, 70, 45), trailPoint(5, 74, 40), trailPoint(12, 80, 30)],
  strength: { rel_return_21d: 3.1, rel_return_63d: -0.4 },
});
const QUIET = rotationTheme('b', { fund: 55, tech: 60, news: 40, trail: [trailPoint(12, 55, 60)] });

beforeEach(() => {
  api.getEconomicThemeRotation.mockReset();
});

describe('RotationView', () => {
  it('prints the comparison dates, both cohorts and a suppressed window', async () => {
    renderView([SPLIT, QUIET]);

    expect(await screen.findByText(/7d compares with the Dec 4 publication/)).toBeInTheDocument();
    expect(screen.getByText(/28d changes unavailable: no publication within 3 days of the comparison date/)).toBeInTheDocument();
    expect(screen.getByText('Ranked now: Fundamentals 2 · Technicals 2 · News flow 2. Ranked Dec 4: 40 · 38 · 51.')).toBeInTheDocument();
    expect(api.getEconomicThemeRotation).toHaveBeenCalledWith({ market: 'US', generationId: 'generation-1' });
  });

  it('shows 7d and 28d changes with a shape-free text marker for each direction', async () => {
    renderView([SPLIT, QUIET]);

    const [split] = await screen.findAllByRole('row', { name: /Theme a/ });
    const cells = within(split).getAllByRole('cell');

    expect(cells[0]).toHaveTextContent('80 high');
    expect(cells[0]).toHaveTextContent('7d +4');
    expect(cells[1]).toHaveTextContent('30 low');
    expect(cells[1]).toHaveTextContent('7d ▼ −12 falling');
    expect(cells[2]).toHaveTextContent('#3 ▲3');
    expect(cells[2]).toHaveTextContent('7d ▲ +15 rising');
    expect(cells[2]).toHaveTextContent('28d — not ranked at one end');
    expect(cells[3]).toHaveTextContent('21d +3.1 pp');
    expect(within(split).getByRole('rowheader')).toHaveTextContent('High fundamentals, low technicals');
    expect(within(split).getByRole('rowheader')).toHaveTextContent('Rising news flow, falling technicals');
  });

  it('keeps the table and chart in step from the keyboard and opens a theme', async () => {
    const user = userEvent.setup();
    const { onOpenTheme } = renderView([SPLIT, QUIET]);
    await screen.findByRole('table', { name: 'Theme rotation' });

    await user.tab();
    while (document.activeElement.textContent !== 'Theme b') await user.tab();

    const quiet = bodyRows().find((row) => row.contains(document.activeElement));
    expect(quiet).toHaveAttribute('aria-current', 'true');
    expect(screen.getByRole('region', { name: 'Selected theme' })).toHaveTextContent('Theme b');
    await user.keyboard('{Enter}');
    expect(onOpenTheme).toHaveBeenCalledWith(expect.objectContaining({ id: 'b' }));
  });

  it('selects a theme from its chart mark and draws its dated trail', async () => {
    const user = userEvent.setup();
    const { container } = renderView([SPLIT, QUIET]);
    await screen.findByRole('table', { name: 'Theme rotation' });

    await user.click(container.querySelector('[data-mark="a"]'));

    expect(bodyRows()[0]).toHaveAttribute('aria-current', 'true');
    const trail = container.querySelector('[data-trail="a"]');
    expect(trail.querySelectorAll('polyline')).toHaveLength(1);
    expect(within(trail).getByText('Dec 1')).toBeInTheDocument();
    expect(within(trail).getByText('Dec 12')).toBeInTheDocument();
    expect(screen.getByRole('region', { name: 'Selected theme' })).toHaveTextContent('3 publications, Dec 1 to Dec 12');
  });

  it('offers market strength as a separate axis without evidence trails', async () => {
    const user = userEvent.setup();
    const { container } = renderView([SPLIT, QUIET]);
    await screen.findByRole('table', { name: 'Theme rotation' });
    await user.click(container.querySelector('[data-mark="a"]'));
    expect(container.querySelector('[data-trail="a"]')).not.toBeNull();

    await user.selectOptions(screen.getByLabelText('Vertical axis'), '21-day return vs benchmark (pp)');

    const chart = screen.getByRole('img', { name: /Fundamentals percentile against 21-day return vs benchmark/ });
    expect(chart).toBeInTheDocument();
    expect(container.querySelectorAll('[data-mark]')).toHaveLength(1);
    expect(container.querySelector('[data-trail]')).toBeNull();
    expect(screen.getByText(/1 theme not plotted: no value on this axis/)).toBeInTheDocument();
    expect(screen.getByText(/Market strength is the cached basket return, not evidence activity/)).toBeInTheDocument();
  });

  it('filters to one divergence from its count', async () => {
    const user = userEvent.setup();
    renderView([SPLIT, QUIET]);
    await screen.findByRole('table', { name: 'Theme rotation' });

    const chip = screen.getByRole('button', { name: 'High fundamentals, low technicals: 1 theme' });
    await user.click(chip);

    expect(chip).toHaveAttribute('aria-pressed', 'true');
    expect(bodyRows()).toHaveLength(1);
    expect(screen.getByText(/2 themes · 1 with a split between signals/)).toBeInTheDocument();
  });

  it('says when a gap or a method change suppresses a window', async () => {
    const payload = rotationPayload([SPLIT]);
    payload.windows['7d'].reason = 'gap_in_history';
    payload.reason = 'newer_publication_uncaptured';
    renderView([SPLIT], { payload });

    expect(await screen.findByText(/7d changes unavailable: a publication in between was not recorded/)).toBeInTheDocument();
    expect(screen.getByText(/a newer publication is not recorded yet/)).toBeInTheDocument();
  });

  it('retries after an error', async () => {
    const user = userEvent.setup();
    renderView([SPLIT], { payload: new Error('offline') });
    api.getEconomicThemeRotation.mockResolvedValue(rotationPayload([SPLIT]));

    await user.click(await screen.findByRole('button', { name: 'Retry' }));

    expect(await screen.findByRole('table', { name: 'Theme rotation' })).toBeInTheDocument();
  });

  it('explains a publication whose history is not recorded yet', async () => {
    renderView([SPLIT], { payload: apiError('generation_not_found') });

    expect(await screen.findByText(/history for this publication is not recorded yet/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
  });

  it('handles no themes and filters that exclude every theme', async () => {
    const user = userEvent.setup();
    const { unmount } = renderView([], { payload: rotationPayload([]) });
    expect(await screen.findByText('No themes to compare in this publication.')).toBeInTheDocument();
    unmount();

    const { onResetFilters } = renderView([SPLIT], { query: { ...QUERY, q: 'nickel' } });
    await user.click(await screen.findByRole('button', { name: 'Reset filters' }));
    expect(onResetFilters).toHaveBeenCalled();
  });

  it('renders 100 themes with 28-point trails in under a second', async () => {
    const user = userEvent.setup();
    const themes = Array.from({ length: 100 }, (_, index) => rotationTheme(`t${index}`, {
      fund: { p: index % 101, d7: (index % 21) - 10, d28: 5 },
      tech: { p: (index * 7) % 101, d7: 10 - (index % 21), d28: -5 },
      news: { p: (index * 3) % 101, d7: change(index % 13, { rank_change: (index % 5) - 2 }), rank: index + 1 },
      members: index % 60,
      trail: Array.from({ length: 28 }, (__, day) => trailPoint(
        day + 1,
        (index + day) % 101,
        (index * 2 + day) % 101,
        { news: day * 3, newsRank: day + 1, breakBefore: day === 14 ? 'gap_in_history' : null },
      )),
      strength: { rel_return_21d: index / 10 - 5 },
    }));
    api.getEconomicThemeRotation.mockResolvedValue(rotationPayload(themes));
    const started = performance.now();
    const { container } = renderWithProviders(
      <RotationView catalog={catalogFor(themes)} query={QUERY} market="US" onOpenTheme={vi.fn()} onResetFilters={vi.fn()} />,
    );
    await waitFor(() => expect(container.querySelectorAll('[data-mark]')).toHaveLength(100));
    const rendered = performance.now() - started;
    expect(bodyRows()).toHaveLength(100);

    const toggled = performance.now();
    await user.click(screen.getByRole('checkbox', { name: 'Show every trail' }));
    const trails = container.querySelectorAll('[data-trail]');
    const withTrails = performance.now() - toggled;

    expect(trails).toHaveLength(100);
    expect(trails[0].querySelectorAll('polyline')).toHaveLength(2);
    console.info(`[rotation render] 100 themes x 28 points: first render ${rendered.toFixed(0)} ms, every trail ${withTrails.toFixed(0)} ms`);
    expect(rendered).toBeLessThan(1000);
    expect(withTrails).toBeLessThan(1000);
  });
});

