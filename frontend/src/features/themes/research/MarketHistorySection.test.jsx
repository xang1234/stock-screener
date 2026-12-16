import { useState } from 'react';
import { fireEvent, screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import MarketConfirmationSection from './MarketConfirmationSection';
import MarketHistorySection from './MarketHistorySection';
import { renderWithProviders } from '../../../test/renderWithProviders';

const api = vi.hoisted(() => ({
  getEconomicThemeMarketHistory: vi.fn(),
  getEconomicThemeMarketConfirmation: vi.fn(),
}));

vi.mock('../../../api/economicThemes', () => api);
vi.mock('recharts', async (importOriginal) => {
  const [recharts, { cloneElement }] = await Promise.all([importOriginal(), import('react')]);
  return { ...recharts, ResponsiveContainer: ({ children }) => cloneElement(children, { width: 600, height: 240 }) };
});

const THEME = '20000000-0000-4000-8000-000000000001';
const GEN_0 = '30000000-0000-4000-8000-000000000000';
const GEN_1 = '30000000-0000-4000-8000-000000000001';
const GEN_2 = '30000000-0000-4000-8000-000000000002';
const MARKETS = [
  { market: 'HK', count: 1, enabled: true },
  { market: 'US', count: 1, enabled: true },
];

const metric = (value, fields = {}) => ({ value, valid_count: 6, eligible_count: 8, reason: null, ...fields });
const horizon = (sessions, fields = {}) => ({
  sessions,
  start_date: '2026-11-03',
  basket_return: 3,
  reason: null,
  benchmark_return: 1,
  benchmark_reason: null,
  relative_return: 2,
  top_contributor_share: 10 / 14,
  top_contributor_reason: null,
  ...fields,
});

function point(sessionDate, fields = {}) {
  return {
    session_date: sessionDate,
    generation_id: GEN_0,
    entry_date: '2026-12-01',
    rebalanced: false,
    eligible_count: 8,
    priced_count: 8,
    missing_count: 0,
    reason: null,
    basket_index: 100,
    benchmark_close: 20,
    benchmark_index: 100,
    index_base_date: '2026-12-01',
    benchmark_index_base_date: '2026-12-02',
    returns: { 5: horizon(5), 21: horizon(21), 63: horizon(63) },
    breadth: {
      pct_above_50ma: metric(50),
      pct_above_200ma: metric(50),
      pct_within_10pct_high: metric(25),
      median_rs: metric(71),
      stage2_share: metric(0.5),
      saved_profile_pass_share: metric(0),
    },
    breadth_change: {
      metric: 'pct_above_50ma', sessions: 5, value: 0, valid_count: 6, eligible_count: 6, reason: null, added_count: 1, removed_count: 2,
    },
    scan_id: 'scan-HK',
    ...fields,
  };
}

// The basket starts a session before the benchmark has a close, misses one
// session, then rebalances to a newer publication.
const hkSeries = () => [
  point('2026-12-01', { rebalanced: true, benchmark_close: null, benchmark_index: null, benchmark_index_base_date: null }),
  point('2026-12-02', { basket_index: 103 }),
  point('2026-12-03', { basket_index: 101.5, benchmark_index: 100.5 }),
  point('2026-12-04', {
    basket_index: null, reason: 'member_price_missing', priced_count: 7, missing_count: 1, benchmark_index: 101,
  }),
  point('2026-12-05', {
    generation_id: GEN_1, entry_date: '2026-12-05', rebalanced: true, basket_index: 102, benchmark_index: 101,
  }),
  point('2026-12-08', {
    generation_id: GEN_1,
    entry_date: '2026-12-05',
    basket_index: 103,
    benchmark_index: 101,
    returns: {
      5: horizon(5, { start_date: '2026-12-01' }),
      21: horizon(21, {
        basket_return: 0, benchmark_return: 0, relative_return: 0,
        top_contributor_share: null, top_contributor_reason: 'zero_total_contribution',
      }),
      63: horizon(63, {
        start_date: null, basket_return: null, reason: 'insufficient_history', benchmark_return: null,
        benchmark_reason: 'insufficient_history', relative_return: null,
        top_contributor_share: null, top_contributor_reason: 'insufficient_history',
      }),
    },
  }),
];

function historyView(market, { series = hkSeries(), generationId = GEN_1, days = 63 } = {}) {
  const hk = market === 'HK';
  return {
    market_history_contract_version: 'economic-theme-market-history-v1',
    calc_version: 'economic-theme-basket-v1',
    methodology: 'chained_point_in_time_equal_weight',
    requested_economic_theme_id: THEME,
    economic_theme_id: THEME,
    generation_id: generationId,
    published_at: '2026-12-08T14:30:00+00:00',
    market,
    as_of: '2026-12-12T14:29:59.999999+00:00',
    days,
    benchmark: {
      symbol: hk ? '2800.HK' : 'SPY', currency: hk ? 'HKD' : 'USD', timezone: hk ? 'Asia/Hong_Kong' : 'America/New_York',
    },
    price_convention: 'adj_close',
    return_unit: 'percent',
    series,
    latest: series.at(-1) ?? null,
    reason: series.length ? null : 'basket_history_unavailable',
  };
}

const httpError = (status, code) => Object.assign(new Error(`HTTP ${status}`), {
  response: { status, data: { detail: { code } } },
});

const renderHistory = (props = {}) => renderWithProviders(
  <MarketHistorySection themeId={THEME} generationId={GEN_1} market="HK" {...props} />,
);
const findHistory = () => screen.findByRole('region', { name: 'Point-in-time basket history' });
const lineStarts = (chart, line) => [...chart.querySelectorAll(`.${line} path.recharts-curve`)]
  .map((path) => path.getAttribute('d').match(/M/g).length);

describe('MarketHistorySection', () => {
  beforeEach(() => {
    api.getEconomicThemeMarketHistory.mockReset();
    api.getEconomicThemeMarketHistory.mockImplementation(async (id, { market, days, generationId }) => (
      historyView(market, { days, generationId })
    ));
    api.getEconomicThemeMarketConfirmation.mockReset();
    api.getEconomicThemeMarketConfirmation.mockRejectedValue(new Error('Network Error'));
  });

  it('plots the chained basket against the benchmark, breaking at gaps and marking rebalances', async () => {
    renderHistory();
    const history = await findHistory();
    const chart = await within(history).findByRole('img', { name: 'Theme basket and 2800.HK, indexed to 100' });

    expect(within(history).getByText(/Chained point-in-time equal-weight basket/)).toBeInTheDocument();
    expect(within(history).getByText('vs 2800.HK · HKD · Asia/Hong_Kong sessions · adjusted closes')).toBeInTheDocument();
    expect(within(history).getByText(
      'Basket indexed to 100 on 2026-12-01; 2800.HK on 2026-12-02, its first close after that.',
    )).toBeInTheDocument();
    expect(within(history).getByText(
      '1 session without a basket value (member price missing); the line breaks there.',
    )).toBeInTheDocument();
    expect(lineStarts(chart, 'history-basket')).toEqual([2]);
    expect(lineStarts(chart, 'history-benchmark')).toEqual([1]);
    expect(within(chart).getAllByText('R')).toHaveLength(2);
    expect(within(history).getByText('R marks 2 rebalances to a newer publication’s members.')).toBeInTheDocument();
    expect(within(history).getByText('Theme basket (solid)')).toBeInTheDocument();
    expect(within(history).getByText('2800.HK (dashed)')).toBeInTheDocument();
    expect(api.getEconomicThemeMarketHistory).toHaveBeenCalledWith(THEME, { market: 'HK', days: 63, generationId: GEN_1 });
  });

  it('dates the latest chained returns and keeps zero returns, shares and breadth changes as values', async () => {
    renderHistory();
    const history = await findHistory();
    const returns = await within(history).findByTestId('history-return-5');

    expect(within(history).getByText('Latest session 2026-12-08')).toBeInTheDocument();
    expect(returns).toHaveTextContent('5 sessions · 2026-12-01 to 2026-12-08');
    expect(returns).toHaveTextContent('+2.0 pp vs 2800.HK');
    expect(returns).toHaveTextContent('Basket +3.0% · 2800.HK +1.0%');
    expect(returns).toHaveTextContent('Top contributor 71.4% of absolute contributions');
    expect(within(history).getByTestId('history-return-21').textContent).toBe(
      '21 sessions · 2026-11-03 to 2026-12-08'
      + '0.0 pp vs 2800.HK'
      + 'Basket 0.0% · 2800.HK 0.0%'
      + 'Top contributor share unavailable: every member returned 0.0%',
    );
    expect(within(history).getByTestId('history-return-63').textContent).toBe(
      '63 sessions · Insufficient history'
      + 'Insufficient history'
      + 'Top contributor share unavailable: insufficient history',
    );
    expect(within(history).getByTestId('history-breadth-change').textContent).toBe(
      'Above 50-session average, 5-session change0.0 pp6 of 6 names held both days · 1 added, 2 removed',
    );
    expect(within(history).getByTestId('history-scan-coverage').textContent).toBe('Scan coverage6 of 8 with an RS rating');
    expect(within(history).getByTestId('history-priced').textContent).toBe('Members priced8 of 8');
  });

  it('reads another window on request, showing loading rather than the last window', async () => {
    let serve126;
    api.getEconomicThemeMarketHistory.mockImplementation((id, { market, days, generationId }) => (days === 126
      ? new Promise((resolve) => { serve126 = () => resolve(historyView(market, { days, generationId, series: hkSeries().slice(1) })); })
      : Promise.resolve(historyView(market, { days, generationId }))));
    const user = userEvent.setup();
    renderHistory();
    const history = await findHistory();
    await within(history).findByRole('img', { name: /indexed to 100/ });
    expect(within(history).getByRole('button', { name: '63 sessions' })).toHaveAttribute('aria-pressed', 'true');

    await user.click(within(history).getByRole('button', { name: '126 sessions' }));

    expect(await within(history).findByText('Loading basket history for HK')).toBeInTheDocument();
    expect(within(history).queryByRole('img', { name: /indexed to 100/ })).not.toBeInTheDocument();
    expect(api.getEconomicThemeMarketHistory).toHaveBeenLastCalledWith(THEME, { market: 'HK', days: 126, generationId: GEN_1 });
    serve126();
    expect(await within(history).findByText(/Basket indexed to 100 on 2026-12-01; 2800\.HK on 2026-12-02/))
      .toBeInTheDocument();
    expect(within(history).getByRole('button', { name: '126 sessions' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('keys each read by its pinned publication', async () => {
    const { rerender } = renderHistory();
    await within(await findHistory()).findByRole('img', { name: /indexed to 100/ });

    rerender(<MarketHistorySection themeId={THEME} generationId={GEN_2} market="HK" />);

    expect(await screen.findByText('Loading basket history for HK')).toBeInTheDocument();
    expect(await screen.findByRole('img', { name: /indexed to 100/ })).toBeInTheDocument();
    expect(api.getEconomicThemeMarketHistory.mock.calls.map(([, params]) => params.generationId)).toEqual([GEN_1, GEN_2]);
  });

  it('sits inside the price check apart from the snapshot, and follows its market without showing the last one', async () => {
    let serveUs;
    api.getEconomicThemeMarketHistory.mockImplementation((id, { market, days, generationId }) => (market === 'US'
      ? new Promise((resolve) => { serveUs = () => resolve(historyView('US', { days, generationId })); })
      : Promise.resolve(historyView(market, { days, generationId }))));
    function PriceCheck() {
      const [market, setMarket] = useState('HK');
      return (
        <MarketConfirmationSection
          themeId={THEME}
          generationId={GEN_1}
          markets={MARKETS}
          market={market}
          onMarketChange={setMarket}
        />
      );
    }
    renderWithProviders(<PriceCheck />);
    const priceCheck = await screen.findByRole('region', { name: 'Price check' });
    const history = within(priceCheck).getByRole('region', { name: 'Point-in-time basket history' });

    expect(await within(priceCheck).findByText('Could not load the price check for HK.')).toBeInTheDocument();
    expect(await within(history).findByText(/^vs 2800\.HK/)).toBeInTheDocument();

    fireEvent.mouseDown(within(priceCheck).getByRole('combobox', { name: 'Market' }));
    fireEvent.click(await screen.findByRole('option', { name: 'US · 1 company' }));

    expect(await within(history).findByText('Loading basket history for US')).toBeInTheDocument();
    expect(within(history).queryByText(/2800\.HK/)).not.toBeInTheDocument();
    serveUs();
    expect(await within(history).findByText(/^vs SPY · USD · America\/New_York/)).toBeInTheDocument();
    expect(api.getEconomicThemeMarketHistory).toHaveBeenLastCalledWith(THEME, { market: 'US', days: 63, generationId: GEN_1 });
  });

  it('says when no history exists yet', async () => {
    api.getEconomicThemeMarketHistory.mockResolvedValue(historyView('HK', { series: [] }));
    renderHistory();
    const history = await findHistory();

    expect(await within(history).findByText('No chained basket history for HK in this window yet.')).toBeInTheDocument();
    expect(within(history).queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  });

  it('says when this publication has no point-in-time history for the theme', async () => {
    api.getEconomicThemeMarketHistory.mockRejectedValue(httpError(404, 'economic_theme_history_not_found'));
    renderHistory();
    const history = await findHistory();

    expect(await within(history).findByText('This publication has no point-in-time history for this theme.'))
      .toBeInTheDocument();
    expect(within(history).queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
  });

  it.each([
    ['unavailable', httpError(503, 'calendar_unavailable'), 'Basket history is unavailable for HK: market calendar unavailable.'],
    ['failing', new Error('Network Error'), 'Could not load basket history for HK.'],
  ])('retries a read that is %s', async (_, error, message) => {
    api.getEconomicThemeMarketHistory.mockRejectedValueOnce(error);
    renderHistory();
    const history = await findHistory();

    expect(await within(history).findByText(message)).toBeInTheDocument();
    fireEvent.click(within(history).getByRole('button', { name: 'Retry' }));
    expect(await within(history).findByRole('img', { name: /indexed to 100/ })).toBeInTheDocument();
    expect(within(history).queryByText(message)).not.toBeInTheDocument();
  });

  it('renders markers for isolated basket and benchmark points on a final-session restart', async () => {
    const finalRestart = [
      point('2026-12-01', { basket_index: 100, benchmark_index: 100, benchmark_index_base_date: '2026-12-01' }),
      point('2026-12-02', { basket_index: 104, benchmark_index: 101, benchmark_index_base_date: '2026-12-01' }),
      point('2026-12-03', {
        rebalanced: true,
        basket_index: 100,
        benchmark_index: 100,
        index_base_date: '2026-12-03',
        benchmark_index_base_date: '2026-12-03',
      }),
    ];
    api.getEconomicThemeMarketHistory.mockResolvedValue(historyView('HK', { series: finalRestart }));
    renderHistory();
    const history = await findHistory();
    const chart = await within(history).findByRole('img', { name: /indexed to 100/ });

    expect(chart.querySelectorAll('circle.history-isolated-dot')).toHaveLength(2);
  });

  it('opens the session data table from the keyboard', async () => {
    const user = userEvent.setup();
    renderHistory();
    const history = await findHistory();
    const toggle = await within(history).findByRole('button', { name: 'Show data table' });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(within(history).queryByRole('table')).not.toBeInTheDocument();

    toggle.focus();
    await user.keyboard('{Enter}');

    const table = within(history).getByRole('table', { name: 'Basket and 2800.HK index by session' });
    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(toggle).toHaveAccessibleName('Hide data table');
    expect(document.getElementById(toggle.getAttribute('aria-controls'))).toContainElement(table);
    expect(within(table).getAllByRole('row').map((row) => row.textContent)).toEqual([
      'SessionBasket2800.HKPricedNote',
      '2026-12-01100.0—8 of 8Rebalanced',
      '2026-12-02103.0100.08 of 8',
      '2026-12-03101.5100.58 of 8',
      '2026-12-04—101.07 of 8Gap: member price missing',
      '2026-12-05102.0101.08 of 8Rebalanced',
      '2026-12-08103.0101.08 of 8',
    ]);

    await user.keyboard('{Enter}');
    expect(within(history).queryByRole('table')).not.toBeInTheDocument();
  });
});
