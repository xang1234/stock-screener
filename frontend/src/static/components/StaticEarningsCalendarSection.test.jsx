import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import StaticEarningsCalendarSection from './StaticEarningsCalendarSection';

const WEEKDAYS = ['MON', 'TUE', 'WED', 'THU', 'FRI'];

const entry = (symbol, name) => ({
  symbol,
  name,
  market: 'US',
  earnings_date: '2026-12-22',
  market_cap_usd: 1_000_000_000,
  currency: 'USD',
  eps_next_q: null,
  last_surprise_pct: null,
});

const week = (start, entriesByDay, extraCount = 0) => {
  const days = WEEKDAYS.map((weekday, i) => {
    const entries = entriesByDay[weekday] ?? [];
    const date = new Date(`${start}T00:00:00Z`);
    date.setUTCDate(date.getUTCDate() + i);
    return {
      date: date.toISOString().slice(0, 10),
      weekday,
      count: entries.length + (weekday === 'TUE' ? extraCount : 0),
      entries,
    };
  });
  const end = days[4].date;
  return { week_start: start, week_end: end, total: days.reduce((s, d) => s + d.count, 0), truncated: extraCount > 0, days };
};

const calendar = {
  weeks: [
    week('2026-12-21', { TUE: [entry('AAPL', 'Apple Inc.'), entry('MSFT', 'Microsoft Corp')] }, 3),
    week('2026-12-28', { WED: [entry('NKE', 'Nike Inc.')] }),
  ],
};

const renderSection = (props = {}) => {
  const onOpenChart = vi.fn();
  renderWithProviders(
    <StaticEarningsCalendarSection
      earningsCalendar={calendar}
      chartEnabledSymbols={new Set(['AAPL'])}
      onOpenChart={onOpenChart}
      {...props}
    />,
  );
  return onOpenChart;
};

describe('StaticEarningsCalendarSection', () => {
  it('renders nothing for a home.json without an earnings calendar', () => {
    renderSection({ earningsCalendar: undefined });
    expect(screen.queryByTestId('static-earnings-calendar-section')).not.toBeInTheDocument();
  });

  it('shows this week, then next week on toggle', async () => {
    const user = userEvent.setup();
    renderSection();

    expect(screen.getByTestId('static-earnings-week-label')).toHaveTextContent('Dec 21 – Dec 25, 2026');
    expect(screen.getByText('5 companies')).toBeInTheDocument();
    expect(screen.getByText('+3 more')).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Next Week' }));
    expect(screen.getByTestId('static-earnings-week-label')).toHaveTextContent('Dec 28 – Jan 1, 2027');
    expect(screen.getByTestId('earnings-entry-NKE')).toBeInTheDocument();
    expect(screen.queryByTestId('earnings-entry-AAPL')).not.toBeInTheDocument();
  });

  it('filters the baked week by ticker or name and recounts', async () => {
    const user = userEvent.setup();
    renderSection();

    await user.type(screen.getByLabelText('Search ticker or name'), 'micro');

    expect(screen.getByTestId('earnings-entry-MSFT')).toBeInTheDocument();
    expect(screen.queryByTestId('earnings-entry-AAPL')).not.toBeInTheDocument();
    expect(screen.getByText('1 companies')).toBeInTheDocument();
    expect(within(screen.getByTestId('earnings-day-TUE')).getByLabelText('1 reporting')).toBeInTheDocument();
    expect(screen.queryByText('+3 more')).not.toBeInTheDocument();
    // Tuesday exported 2 of 5 reporters, so the search cannot see the other 3.
    expect(screen.getByText(/Search covers the exported top reporters per day/)).toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'Next Week' }));
    expect(screen.queryByText(/Search covers the exported/)).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'This Week' }));

    await user.clear(screen.getByLabelText('Search ticker or name'));
    await user.type(screen.getByLabelText('Search ticker or name'), 'zzz');
    expect(screen.getByText(/No expected earnings reports for this week match the search/)).toBeInTheDocument();
  });

  it('opens charts only for chart-enabled symbols and never links to live pages', async () => {
    const user = userEvent.setup();
    const onOpenChart = renderSection();

    await user.click(screen.getByRole('button', { name: 'AAPL' }));
    expect(onOpenChart).toHaveBeenCalledWith('AAPL', ['AAPL']);

    const msft = screen.getByTestId('earnings-entry-MSFT');
    expect(within(msft).queryByRole('button', { name: 'MSFT' })).not.toBeInTheDocument();
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
  });
});
