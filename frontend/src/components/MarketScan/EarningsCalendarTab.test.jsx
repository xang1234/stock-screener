import { MemoryRouter } from 'react-router-dom';
import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import EarningsCalendarTab from './EarningsCalendarTab';

const getWeeklyEarningsCalendar = vi.fn();
const getWatchlists = vi.fn();

vi.mock('../../api/earningsCalendar', () => ({
  getWeeklyEarningsCalendar: (...args) => getWeeklyEarningsCalendar(...args),
}));

vi.mock('../../api/userWatchlists', () => ({
  getWatchlists: (...args) => getWatchlists(...args),
}));

vi.mock('../../contexts/MarketContext', () => ({
  useMarket: () => ({ selectedMarket: 'US' }),
}));

const entry = (symbol, overrides = {}) => ({
  symbol,
  name: `${symbol} Inc.`,
  market: 'US',
  earnings_date: '2026-12-22',
  market_cap: 3_000_000_000_000,
  market_cap_usd: 3_000_000_000_000,
  currency: 'USD',
  eps_next_q: null,
  last_surprise_pct: null,
  watchlist_ids: [],
  watchlist_names: [],
  ...overrides,
});

const WEEKDAYS = ['MON', 'TUE', 'WED', 'THU', 'FRI'];

const calendar = (entriesByDay = {}) => {
  const days = WEEKDAYS.map((weekday, i) => {
    const entries = entriesByDay[weekday] ?? [];
    return { date: `2026-12-${21 + i}`, weekday, count: entries.length, entries };
  });
  return {
    week_start: '2026-12-21',
    week_end: '2026-12-25',
    market: 'US',
    total: days.reduce((sum, day) => sum + day.count, 0),
    truncated: false,
    days,
  };
};

const reportingWeek = () => calendar({
  TUE: [
    entry('AAPL', { eps_next_q: 2.1, last_surprise_pct: 4.25, watchlist_names: ['Leaders'] }),
    entry('MSFT', { market_cap_usd: 2_000_000_000_000, last_surprise_pct: -3 }),
  ],
  THU: [entry('NVDA')],
});

const lastParams = () => getWeeklyEarningsCalendar.mock.calls.at(-1)[0];

const renderPage = () => renderWithProviders(
  <MemoryRouter>
    <EarningsCalendarTab />
  </MemoryRouter>,
);

describe('EarningsCalendarTab', () => {
  beforeEach(() => {
    // Fake only Date so "this week" is fixed while the search debounce runs on real timers.
    vi.useFakeTimers({ toFake: ['Date'] });
    vi.setSystemTime(new Date(2026, 11, 23, 12));
    getWeeklyEarningsCalendar.mockReset();
    getWatchlists.mockReset();
    getWatchlists.mockResolvedValue({
      watchlists: [{ id: 1, name: 'Leaders' }, { id: 2, name: 'Earnings Watch' }],
      total: 2,
    });
    getWeeklyEarningsCalendar.mockResolvedValue(reportingWeek());
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('renders the Mon-Fri grid with week label, counts and company cards', async () => {
    renderPage();

    expect(await screen.findByTestId('earnings-week-label')).toHaveTextContent('Dec 21 – Dec 25, 2026');
    expect(screen.getByText('3 companies')).toBeInTheDocument();
    WEEKDAYS.forEach((weekday) => expect(screen.getByTestId(`earnings-day-${weekday}`)).toBeInTheDocument());

    const tuesday = screen.getByTestId('earnings-day-TUE');
    expect(within(tuesday).getByText('22')).toBeInTheDocument();
    expect(within(tuesday).getByLabelText('2 reporting')).toBeInTheDocument();
    expect(within(screen.getByTestId('earnings-day-MON')).getByText('No reports')).toBeInTheDocument();

    const aapl = screen.getByTestId('earnings-entry-AAPL');
    expect(within(aapl).getByRole('link', { name: 'AAPL' })).toHaveAttribute('href', '/stocks/AAPL');
    expect(within(aapl).getByText('AAPL Inc.')).toBeInTheDocument();
    expect(within(aapl).getByText('$3.0T')).toBeInTheDocument();
    expect(within(aapl).getByText('Est. EPS 2.10')).toBeInTheDocument();
    expect(within(aapl).getByText('Last +4.3%')).toBeInTheDocument();
    expect(within(aapl).getByText('Leaders')).toBeInTheDocument();
    expect(within(screen.getByTestId('earnings-entry-MSFT')).getByText('Last -3.0%')).toBeInTheDocument();

    expect(lastParams()).toEqual({ week_start: '2026-12-23', market: 'US' });
    expect(screen.queryByTestId('market-badge-US')).not.toBeInTheDocument();
  });

  it('moves forward through weeks and back to this week, never into past weeks', async () => {
    // Echo the requested anchor as the week so the label shows which week loaded.
    getWeeklyEarningsCalendar.mockImplementation(async ({ week_start: weekStart }) => ({
      ...calendar(),
      week_start: weekStart,
      week_end: weekStart,
    }));
    const user = userEvent.setup();
    renderPage();
    const label = () => screen.getByTestId('earnings-week-label');
    const button = (name) => screen.getByRole('button', { name });
    await waitFor(() => expect(label()).toHaveTextContent('Dec 23 – Dec 23, 2026'));
    expect(button('This Week')).toBeDisabled();
    expect(button('Previous Week')).toBeDisabled();

    await user.click(button('Next Week'));
    await user.click(button('Next Week'));
    await waitFor(() => expect(label()).toHaveTextContent('Jan 6 – Jan 6, 2027'));

    await user.click(button('Previous Week'));
    await waitFor(() => expect(label()).toHaveTextContent('Dec 30 – Dec 30, 2026'));

    await user.click(button('This Week'));
    await waitFor(() => expect(label()).toHaveTextContent('Dec 23 – Dec 23, 2026'));
    expect(button('Previous Week')).toBeDisabled();
  });

  it('filters by watchlist scope', async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByTestId('earnings-week-label');

    await user.click(screen.getByRole('combobox', { name: 'Scope' }));
    await user.click(await screen.findByRole('option', { name: 'Leaders' }));
    await waitFor(() => expect(lastParams()).toMatchObject({ watchlist_id: 1 }));

    await user.click(screen.getByRole('combobox', { name: 'Scope' }));
    await user.click(await screen.findByRole('option', { name: 'All watchlists' }));
    await waitFor(() => expect(lastParams()).toMatchObject({ watchlists_only: true }));
    expect(lastParams()).not.toHaveProperty('watchlist_id');
  });

  it('searches by ticker or name after typing stops', async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByTestId('earnings-week-label');

    await user.type(screen.getByLabelText('Search ticker or name'), ' app ');

    await waitFor(() => expect(lastParams()).toMatchObject({ search: 'app' }));
    expect(getWeeklyEarningsCalendar.mock.calls.some(([params]) => params.search === 'a')).toBe(false);
  });

  it('switches to all markets and badges rows only once that week loads', async () => {
    let resolveAll;
    getWeeklyEarningsCalendar.mockImplementation((params) => (
      params.market === 'ALL'
        ? new Promise((resolve) => { resolveAll = () => resolve({ ...reportingWeek(), market: null }); })
        : Promise.resolve(reportingWeek())
    ));
    const user = userEvent.setup();
    renderPage();
    await screen.findByTestId('earnings-week-label');

    await user.click(within(screen.getByRole('group', { name: 'Market' })).getByRole('button', { name: 'All markets' }));

    await waitFor(() => expect(lastParams()).toMatchObject({ market: 'ALL' }));
    // The US week stays on screen, dimmed and unbadged, while all markets load.
    const grid = () => screen.getByTestId('earnings-day-TUE').closest('[aria-busy]');
    expect(grid()).toHaveAttribute('aria-busy', 'true');
    expect(screen.queryByTestId('market-badge-US')).not.toBeInTheDocument();

    resolveAll();
    expect(await screen.findAllByTestId('market-badge-US')).toHaveLength(3);
    expect(grid()).toHaveAttribute('aria-busy', 'false');
  });

  it('shows an empty-week state', async () => {
    getWeeklyEarningsCalendar.mockResolvedValue(calendar());
    renderPage();

    expect(await screen.findByText(/No expected earnings reports for this week/)).toBeInTheDocument();
    expect(screen.getByText('0 companies')).toBeInTheDocument();
    expect(screen.queryByTestId('earnings-day-MON')).not.toBeInTheDocument();
  });

  it('shows an error alert when the calendar fails to load', async () => {
    getWeeklyEarningsCalendar.mockRejectedValue(new Error('boom'));
    renderPage();

    expect(await screen.findByText('Failed to load earnings calendar: boom')).toBeInTheDocument();
  });
});
