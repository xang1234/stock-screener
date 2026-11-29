import { MemoryRouter } from 'react-router-dom';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import MarketSelector from '../components/Layout/MarketSelector';
import { MarketProvider } from '../contexts/MarketContext';
import { renderWithProviders } from '../test/renderWithProviders';
import ValidationPage from './ValidationPage';

const getValidationOverview = vi.fn();
const formatDate = (value) => new Intl.DateTimeFormat('en-US', { timeZone: 'UTC' }).format(new Date(`${value}T00:00:00Z`));

vi.mock('../api/validation', () => ({
  getValidationOverview: (...args) => getValidationOverview(...args),
}));

vi.mock('../components/Validation/FactorAttributionCard', () => ({
  default: ({ sourceKind }) => <div>{`Factor attribution for ${sourceKind}`}</div>,
}));

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => ({
    primaryMarket: 'US',
    enabledMarkets: ['US', 'HK'],
    supportedMarkets: ['US', 'HK'],
    marketCatalog: {
      markets: [
        { code: 'US', label: 'United States' },
        { code: 'HK', label: 'Hong Kong' },
      ],
    },
  }),
}));

const emptyOverview = (market) => ({
  source_kind: 'scan_pick',
  lookback_days: 90,
  market,
  benchmark_symbol: null,
  horizons: [],
  recent_events: [],
  groups: [],
  freshness: {},
  degraded_reasons: [],
});

const groupHorizon = (horizonSessions, sampleSize, avgReturnPct, excessSampleSize = sampleSize, thin = sampleSize < 20) => ({
  horizon_sessions: horizonSessions,
  sample_size: sampleSize,
  positive_rate: 0.6,
  avg_return_pct: avgReturnPct,
  avg_excess_return_pct: 1.2,
  excess_sample_size: excessSampleSize,
  avg_stopped_return_pct: -0.5,
  stopped_out_rate: 0.25,
  thin,
});

const recentSummary = (sampleSize, positiveRate, thin) => ({
  horizon_sessions: 5,
  sample_size: sampleSize,
  positive_rate: positiveRate,
  thin,
});

const overviewGroups = [
  {
    dimension: 'market_state',
    label: 'Market Cycle at Signal',
    value: 'uptrend',
    horizons: [groupHorizon(5, 30, 1.0), groupHorizon(20, 25, 3.0)],
    recent: recentSummary(24, 0.71, false),
  },
  {
    dimension: 'market_state',
    label: 'Market Cycle at Signal',
    value: 'rally_attempt',
    horizons: [groupHorizon(5, 12, -0.4), groupHorizon(20, 21, 2.0)],
    recent: recentSummary(6, 0.33, true),
  },
  {
    dimension: 'stage',
    label: 'Stage',
    value: '2',
    horizons: [groupHorizon(1, 40, 0.3), groupHorizon(5, 18, 1.4), groupHorizon(20, 32, 4.6), groupHorizon(60, 0, null)],
  },
  {
    dimension: 'stage',
    label: 'Stage',
    value: '3',
    horizons: [groupHorizon(1, 9, -0.2), groupHorizon(5, 8, -1.1), groupHorizon(20, 6, -3.8, 4), groupHorizon(60, 0, null)],
  },
  {
    dimension: 'action_state',
    label: 'Action State',
    value: 'setup_ready',
    horizons: [groupHorizon(5, 30, 1.0, 30, true), groupHorizon(20, 22, 3.3)],
  },
  {
    dimension: 'setup_pattern',
    label: 'Setup Pattern',
    value: 'cup_with_handle',
    horizons: [groupHorizon(5, 26, 0.8), groupHorizon(20, 20, 2.9)],
  },
  {
    dimension: 'extension_band',
    label: 'Extension vs 50DMA',
    value: '30%+',
    horizons: [groupHorizon(1, 25, 0.9), groupHorizon(5, 24, 2.2), groupHorizon(20, 21, 5.1), groupHorizon(60, 0, null)],
  },
];

describe('ValidationPage', () => {
  beforeEach(() => {
    getValidationOverview.mockReset();
    window.localStorage.clear();
  });

  it('renders overview metrics, events, and an empty group table', async () => {
    getValidationOverview.mockResolvedValue({
      source_kind: 'scan_pick',
      lookback_days: 90,
      market: 'US',
      benchmark_symbol: 'SPY',
      stop_loss_pct: 7,
      horizons: [
        { horizon_sessions: 1, thin: true, sample_size: 40, positive_rate: 0.58, avg_return_pct: 1.2, median_return_pct: 0.9, avg_excess_return_pct: 0.4, median_excess_return_pct: 0.2, excess_sample_size: 10, avg_stopped_return_pct: 1.0, median_stopped_return_pct: 0.9, stopped_out_rate: 0.08, avg_mfe_pct: 2.0, avg_mae_pct: -1.0, skipped_missing_history: 1 },
        { horizon_sessions: 5, thin: true, sample_size: 11, positive_rate: 0.55, avg_return_pct: 2.4, median_return_pct: 1.8, avg_excess_return_pct: 1.1, median_excess_return_pct: 0.6, excess_sample_size: 9, avg_stopped_return_pct: 1.9, median_stopped_return_pct: 1.5, stopped_out_rate: 0.18, avg_mfe_pct: 4.7, avg_mae_pct: -2.1, skipped_missing_history: 2 },
        { horizon_sessions: 20, thin: false, sample_size: 8, positive_rate: 0.5, avg_return_pct: 3.1, median_return_pct: 1.2, avg_excess_return_pct: 1.4, median_excess_return_pct: 0.3, excess_sample_size: 8, avg_stopped_return_pct: -1.5, median_stopped_return_pct: -2.0, stopped_out_rate: 0.35, avg_mfe_pct: 9.4, avg_mae_pct: -5.2, skipped_missing_history: 3 },
        { horizon_sessions: 60, thin: true, sample_size: 0, positive_rate: null, avg_return_pct: null, median_return_pct: null, avg_excess_return_pct: null, median_excess_return_pct: null, excess_sample_size: 0, avg_stopped_return_pct: null, median_stopped_return_pct: null, stopped_out_rate: null, avg_mfe_pct: null, avg_mae_pct: null, skipped_missing_history: 1, pending_windows: 10 },
      ],
      recent_events: [
        {
          source_kind: 'scan_pick',
          source_ref: 'run:12',
          event_at: '2026-04-01',
          entry_at: '2026-04-02',
          return_1s_pct: 1.4,
          return_5s_pct: 3.1,
          return_20s_pct: 6.5,
          return_60s_pct: 12.0,
          excess_return_5s_pct: 2.2,
          mfe_5s_pct: 4.2,
          mae_5s_pct: -1.2,
          counted: true,
          counted_horizons: [1, 5, 20, 60],
          attributes: { symbol: 'NVDA' },
        },
        {
          source_kind: 'scan_pick',
          source_ref: 'run:11',
          event_at: '2026-03-20',
          entry_at: '2026-03-23',
          return_1s_pct: 0.5,
          return_5s_pct: 1.0,
          return_20s_pct: 2.0,
          return_60s_pct: null,
          counted: false,
          counted_horizons: [1, 20],
          attributes: { symbol: 'AMD' },
        },
      ],
      groups: [],
      freshness: {
        latest_feature_as_of_date: '2026-04-01',
        latest_theme_alert_at: '2026-04-02T03:00:00Z',
        price_cache_period: '2y',
      },
      degraded_reasons: [],
    });

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    expect(await screen.findByRole('heading', { name: 'Backtest' })).toBeInTheDocument();
    expect(screen.getByText('Recent Events')).toBeInTheDocument();
    expect(screen.getByText('By Group')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'NVDA' })).toHaveAttribute('href', '/stocks/NVDA');
    expect(screen.getByText('No grouped results for this selection.')).toBeInTheDocument();
    expect(screen.getByText(formatDate('2026-04-01'))).toBeInTheDocument();
    expect(screen.getByText(formatDate('2026-04-02'))).toBeInTheDocument();
    const cardTitles = screen.getAllByText(/^\d+ Sessions?$/).map((title) => title.textContent);
    expect(cardTitles).toEqual(['1 Session', '5 Sessions', '20 Sessions', '60 Sessions']);
    const oneSession = within(screen.getByText('1 Session').closest('.MuiCardContent-root'));
    expect(oneSession.getByText('Few dates')).toBeInTheDocument();
    const fiveSessions = within(screen.getByText('5 Sessions').closest('.MuiCardContent-root'));
    expect(fiveSessions.getByText('Small sample')).toBeInTheDocument();
    expect(fiveSessions.getByText('Avg vs SPY (no stop, n=9)').nextSibling).toHaveTextContent('1.1%');
    expect(fiveSessions.getByText('Median vs SPY (no stop, n=9)').nextSibling).toHaveTextContent('0.6%');
    expect(fiveSessions.getByText('Avg MFE (no stop)').nextSibling).toHaveTextContent('4.7%');
    expect(fiveSessions.getByText('Avg MAE (no stop)').nextSibling).toHaveTextContent('-2.1%');
    const twentySessions = within(screen.getByText('20 Sessions').closest('.MuiCardContent-root'));
    expect(twentySessions.getByText('Avg with 7% stop').nextSibling).toHaveTextContent('-1.5%');
    expect(twentySessions.getByText('Median with 7% stop').nextSibling).toHaveTextContent('-2.0%');
    expect(twentySessions.getByText('Stopped out').nextSibling).toHaveTextContent('35%');
    expect(twentySessions.queryByText(/Small sample|Few dates/)).not.toBeInTheDocument();
    const sixtySessions = within(screen.getByText('60 Sessions').closest('.MuiCardContent-root'));
    expect(sixtySessions.getByText('Pending').nextSibling).toHaveTextContent('10');
    expect(sixtySessions.queryByText(/Small sample|Few dates/)).not.toBeInTheDocument();
    expect(sixtySessions.getByText('Skipped').nextSibling).toHaveTextContent('1');
    const eventRow = screen.getByRole('link', { name: 'NVDA' }).closest('tr');
    const headers = screen.getAllByRole('columnheader').map((cell) => cell.textContent);
    expect(headers.slice(headers.indexOf('1S'), headers.indexOf('60S') + 1)).toEqual(['1S', '5S', '20S', '60S']);
    expect(eventRow.cells[headers.indexOf('5S vs SPY')]).toHaveTextContent('2.2%');
    expect(eventRow.cells[headers.indexOf('20S')]).toHaveTextContent('6.5%');
    expect(eventRow.cells[headers.indexOf('60S')]).toHaveTextContent('12.0%');
    expect(within(eventRow).queryByText('repeat')).not.toBeInTheDocument();
    const repeatRow = screen.getByRole('link', { name: 'AMD' }).closest('tr');
    expect(within(repeatRow).getByText('repeat')).toBeInTheDocument();
    expect(repeatRow).not.toHaveStyle({ opacity: '0.55' });
    for (const header of ['1S', '20S']) {
      expect(repeatRow.cells[headers.indexOf(header)].className).toBe(eventRow.cells[headers.indexOf(header)].className);
    }
    for (const header of ['5S', '60S', '5S vs SPY', 'MFE', 'MAE']) {
      const cell = repeatRow.cells[headers.indexOf(header)];
      expect(cell.className).not.toBe(eventRow.cells[headers.indexOf(header)].className);
      expect(cell).toHaveStyle({ color: 'rgb(139, 147, 167)' });
      expect(cell).not.toHaveStyle({ opacity: '0.55' });
    }
  });

  it('compares the last entry sessions with the full lookback at five sessions', async () => {
    getValidationOverview.mockResolvedValue({
      ...emptyOverview('US'),
      benchmark_symbol: 'SPY',
      stop_loss_pct: 7,
      horizons: [
        { horizon_sessions: 1, sample_size: 80, positive_rate: 0.9, median_return_pct: 9.9, median_excess_return_pct: 9.9, stopped_out_rate: 0.9, thin: false },
        { horizon_sessions: 5, sample_size: 60, positive_rate: 0.55, median_return_pct: 1.8, median_excess_return_pct: 0.6, excess_sample_size: 60, stopped_out_rate: 0.18, thin: false },
      ],
      recent: {
        horizon_sessions: 5,
        sessions: 20,
        entries_from: '2026-03-02',
        entries_through: '2026-03-27',
        summary: { horizon_sessions: 5, sample_size: 14, positive_rate: 0.43, median_return_pct: -0.8, median_excess_return_pct: -1.2, excess_sample_size: 1, stopped_out_rate: 0.21, effective_dates: 9, thin: true },
      },
    });

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    const section = within((await screen.findByText('Last 20 entry sessions')).closest('.MuiCardContent-root'));
    expect(section.getByText(`Entered ${formatDate('2026-03-02')} to ${formatDate('2026-03-27')}, 5-session results`)).toBeInTheDocument();
    expect(section.getByText('Small sample')).toBeInTheDocument();
    const pair = (label) => Array.from(section.getByText(label).parentElement.children).map((cell) => cell.textContent);
    expect(pair('Sample')).toEqual(['Sample', '14', '90D: 60']);
    expect(pair('Positive')).toEqual(['Positive', '43%', '90D: 55%']);
    expect(pair('Median')).toEqual(['Median', '-0.8%', '90D: 1.8%']);
    expect(pair('Median vs SPY')).toEqual(['Median vs SPY', '-1.2% (n=1)', '90D: 0.6%']);
    expect(pair('Stopped out')).toEqual(['Stopped out', '21%', '90D: 18%']);
  });

  it('shows factor attribution for US scan and replay picks only', async () => {
    getValidationOverview.mockImplementation((sourceKind) => Promise.resolve({ ...emptyOverview('US'), source_kind: sourceKind }));
    const user = userEvent.setup();
    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    expect(await screen.findByText('Factor attribution for scan_pick')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Theme Alerts' }));
    expect(screen.queryByText(/^Factor attribution for/)).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Replay (Minervini)' }));
    expect(await screen.findByText('Factor attribution for replay_pick')).toBeInTheDocument();
  });

  it('hides factor attribution outside the US', async () => {
    getValidationOverview.mockImplementation((sourceKind, lookbackDays, market) => Promise.resolve(emptyOverview(market)));
    const user = userEvent.setup();
    renderWithProviders(
      <MemoryRouter>
        <MarketProvider>
          <MarketSelector />
          <ValidationPage />
        </MarketProvider>
      </MemoryRouter>
    );

    expect(await screen.findByText('Factor attribution for scan_pick')).toBeInTheDocument();
    fireEvent.mouseDown(screen.getByRole('combobox', { name: /market/i }));
    await user.click(await screen.findByRole('option', { name: /Hong Kong/i }));

    await waitFor(() => expect(getValidationOverview).toHaveBeenLastCalledWith('scan_pick', 90, 'HK'));
    expect(screen.queryByText(/^Factor attribution for/)).not.toBeInTheDocument();
  });

  it('says in one line when the calendar is too short for a recent window', async () => {
    getValidationOverview.mockResolvedValue({ ...emptyOverview('US'), recent: null });

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    expect(await screen.findByText('No recent window: the market calendar holds too few sessions.')).toBeInTheDocument();
    expect(screen.queryByText(/entry sessions$/)).not.toBeInTheDocument();
  });

  it('keeps the comparison when the recent window holds no closed result', async () => {
    getValidationOverview.mockResolvedValue({
      ...emptyOverview('US'),
      horizons: [{ horizon_sessions: 5, sample_size: 60, positive_rate: 0.55, excess_sample_size: 60, thin: false }],
      recent: {
        horizon_sessions: 5,
        sessions: 20,
        entries_from: '2026-03-02',
        entries_through: '2026-03-27',
        summary: { horizon_sessions: 5, sample_size: 0, excess_sample_size: 0, thin: true },
      },
    });

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    const section = within((await screen.findByText('Last 20 entry sessions')).closest('.MuiCardContent-root'));
    expect(section.getByText('No pick in this window has a closed 5-session result yet.')).toBeInTheDocument();
    const pair = (label) => Array.from(section.getByText(label).parentElement.children).map((cell) => cell.textContent);
    expect(pair('Sample')).toEqual(['Sample', '0', '90D: 60']);
    expect(pair('Positive')).toEqual(['Positive', '-', '90D: 55%']);
    expect(section.queryByText('Small sample')).not.toBeInTheDocument();
  });

  it('updates the query when source and lookback controls change', async () => {
    getValidationOverview
      .mockResolvedValueOnce({
        source_kind: 'scan_pick',
        lookback_days: 90,
        market: 'US',
        horizons: [],
        recent_events: [],
        groups: [],
        freshness: {},
        degraded_reasons: [],
      })
      .mockResolvedValueOnce({
        source_kind: 'theme_alert',
        lookback_days: 90,
        market: 'US',
        horizons: [],
        recent_events: [],
        groups: [],
        freshness: {},
        degraded_reasons: [],
      })
      .mockResolvedValueOnce({
        source_kind: 'theme_alert',
        lookback_days: 180,
        market: 'US',
        horizons: [],
        recent_events: [],
        groups: [],
        freshness: {},
        degraded_reasons: ['missing_price_cache'],
      });

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    await screen.findByRole('heading', { name: 'Backtest' });
    fireEvent.click(screen.getByRole('button', { name: 'Theme Alerts' }));
    fireEvent.click(screen.getByRole('button', { name: '180D' }));

    expect(await screen.findByText(/validation is partially degraded/i)).toBeInTheDocument();
    expect(getValidationOverview).toHaveBeenCalledWith('theme_alert', 180, 'US');
  });

  it('switches group stats with the horizon picker and marks small samples', async () => {
    getValidationOverview.mockResolvedValue({
      ...emptyOverview('US'),
      benchmark_symbol: 'SPY',
      stop_loss_pct: 7,
      groups: overviewGroups,
    });

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    const table = await screen.findByRole('table', { name: 'By group' });
    const headers = within(table).getAllByRole('columnheader').map((cell) => cell.textContent);
    expect(headers).toEqual(['Group', 'Sample', 'Positive', 'Avg Return', 'Avg vs SPY (no stop)', 'Avg with 7% stop', 'Stopped out', 'Recent 5S positive']);
    const rowText = () => within(table).getAllByRole('row').slice(1).map((row) => (
      Array.from(row.cells).map((cell) => cell.textContent)
    ));
    const cells = (label) => within(table).getByText(label).closest('tr').cells;
    expect(rowText()).toEqual([
      ['Market Cycle at Signal'],
      ['Uptrend', '25', '60%', '3.0%', '1.2%', '-0.5%', '25%', '71% (n=24)'],
      ['Rally attempt', '21', '60%', '2.0%', '1.2%', '-0.5%', '25%', '33% (n=6)Small sample'],
      ['Stage'],
      ['2', '32', '60%', '4.6%', '1.2%', '-0.5%', '25%', '-'],
      ['3', '6', '60%', '-3.8%', '1.2% (n=4)', '-0.5%', '25%', '-'],
      ['Action State'],
      ['Setup Ready', '22', '60%', '3.3%', '1.2%', '-0.5%', '25%', '-'],
      ['Setup Pattern'],
      ['Cup With Handle', '20', '60%', '2.9%', '1.2%', '-0.5%', '25%', '-'],
      ['Extension vs 50DMA'],
      ['30%+', '21', '60%', '5.1%', '1.2%', '-0.5%', '25%', '-'],
    ]);
    expect(cells('3')[1]).toHaveAttribute('title', 'Small sample');
    expect(cells('2')[1]).not.toHaveAttribute('title');
    expect(getComputedStyle(within(table).getByText('3')).color).not.toBe(
      getComputedStyle(within(table).getByText('2')).color,
    );
    const thinRecent = cells('Rally attempt')[7];
    const solidRecent = cells('Uptrend')[7];
    expect(within(thinRecent).getByText('Small sample')).toBeInTheDocument();
    expect(solidRecent).toHaveTextContent(/^71% \(n=24\)$/);
    expect(getComputedStyle(thinRecent).color).not.toBe(getComputedStyle(solidRecent).color);

    fireEvent.click(screen.getByRole('button', { name: '5S' }));

    expect(rowText()).toEqual([
      ['Market Cycle at Signal'],
      ['Uptrend', '30', '60%', '1.0%', '1.2%', '-0.5%', '25%', '71% (n=24)'],
      ['Rally attempt', '12', '60%', '-0.4%', '1.2%', '-0.5%', '25%', '33% (n=6)Small sample'],
      ['Stage'],
      ['2', '18', '60%', '1.4%', '1.2%', '-0.5%', '25%', '-'],
      ['3', '8', '60%', '-1.1%', '1.2%', '-0.5%', '25%', '-'],
      ['Action State'],
      ['Setup Ready', '30', '60%', '1.0%', '1.2%', '-0.5%', '25%', '-'],
      ['Setup Pattern'],
      ['Cup With Handle', '26', '60%', '0.8%', '1.2%', '-0.5%', '25%', '-'],
      ['Extension vs 50DMA'],
      ['30%+', '24', '60%', '2.2%', '1.2%', '-0.5%', '25%', '-'],
    ]);
    expect(cells('2')[1]).toHaveAttribute('title', 'Small sample');
    expect(cells('30%+')[1]).not.toHaveAttribute('title');
    expect(cells('Setup Ready')[1]).toHaveAttribute('title', 'Few dates');

    fireEvent.click(screen.getByRole('button', { name: '60S' }));

    expect(cells('2')[1]).toHaveTextContent('0');
    expect(cells('Setup Ready')[1]).toHaveTextContent('0');
    expect(cells('Setup Ready')[1]).toHaveAttribute('title', 'Small sample');
    // The 60-session base is thin, but the recent 5-session cell keeps its own styling.
    const uptrend = cells('Uptrend');
    expect(getComputedStyle(uptrend[7]).color).not.toBe(getComputedStyle(uptrend[1]).color);
    expect(uptrend[7]).not.toHaveAttribute('title');
  });

  it('requests replay picks and explains what the replay is when Replay is chosen', async () => {
    getValidationOverview.mockImplementation((sourceKind, lookbackDays, market) => (
      Promise.resolve({
        ...emptyOverview(market),
        source_kind: sourceKind,
        freshness: { latest_replay_as_of_date: '2026-10-29' },
      })
    ));

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    await screen.findByRole('heading', { name: 'Backtest' });
    expect(screen.queryByText(/survivor-biased/i)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Replay (Minervini)' }));

    await waitFor(() => {
      expect(getValidationOverview).toHaveBeenLastCalledWith('replay_pick', 90, 'US');
    });
    expect(await screen.findByText(
      "Price-only Minervini replay: the top 10 per session among stocks passing the template. "
      + "Survivor-biased (today's universe) and not the live composite score. "
      + 'Replayed through 2026-10-29.',
    )).toBeInTheDocument();
  });

  it('says when nothing has been replayed for the market', async () => {
    getValidationOverview.mockImplementation((sourceKind, lookbackDays, market) => (
      Promise.resolve({ ...emptyOverview(market), source_kind: sourceKind })
    ));

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    fireEvent.click(await screen.findByRole('button', { name: 'Replay (Minervini)' }));

    expect(await screen.findByText(/No replay picks are stored for this market yet\.$/)).toBeInTheDocument();
  });

  it('scopes the scorecard to the market chosen in the header selector', async () => {
    getValidationOverview.mockImplementation((sourceKind, lookbackDays, market) => (
      Promise.resolve(emptyOverview(market))
    ));
    const user = userEvent.setup();

    renderWithProviders(
      <MemoryRouter>
        <MarketProvider>
          <MarketSelector />
          <ValidationPage />
        </MarketProvider>
      </MemoryRouter>
    );

    await screen.findByRole('heading', { name: 'Backtest' });
    expect(getValidationOverview).toHaveBeenLastCalledWith('scan_pick', 90, 'US');
    fireEvent.mouseDown(screen.getByRole('combobox', { name: /market/i }));
    await user.click(await screen.findByRole('option', { name: /Hong Kong/i }));

    await waitFor(() => {
      expect(getValidationOverview).toHaveBeenLastCalledWith('scan_pick', 90, 'HK');
    });
  });

  it("shows the loading state, not the previous market's scorecard, while a new market loads", async () => {
    let resolveHk;
    getValidationOverview.mockImplementation((sourceKind, lookbackDays, market) => (
      market === 'HK'
        ? new Promise((resolve) => { resolveHk = resolve; })
        : Promise.resolve({ ...emptyOverview('US'), benchmark_symbol: 'SPY' })
    ));
    const user = userEvent.setup();

    renderWithProviders(
      <MemoryRouter>
        <MarketProvider>
          <MarketSelector />
          <ValidationPage />
        </MarketProvider>
      </MemoryRouter>
    );

    expect(await screen.findByRole('columnheader', { name: '5S vs SPY' })).toBeInTheDocument();
    fireEvent.mouseDown(screen.getByRole('combobox', { name: /market/i }));
    await user.click(await screen.findByRole('option', { name: /Hong Kong/i }));
    await waitFor(() => {
      expect(getValidationOverview).toHaveBeenLastCalledWith('scan_pick', 90, 'HK');
    });

    expect(screen.queryByRole('columnheader', { name: '5S vs SPY' })).not.toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toBeInTheDocument();
    resolveHk({ ...emptyOverview('HK'), benchmark_symbol: '2800.HK' });
    expect(await screen.findByRole('columnheader', { name: '5S vs 2800.HK' })).toBeInTheDocument();
  });

  it("shows the loading state, not the previous source's scorecard, while Replay loads", async () => {
    let resolveReplay;
    getValidationOverview.mockImplementation((sourceKind) => (
      sourceKind === 'replay_pick'
        ? new Promise((resolve) => { resolveReplay = resolve; })
        : Promise.resolve({ ...emptyOverview('US'), benchmark_symbol: 'SPY' })
    ));

    renderWithProviders(
      <MemoryRouter>
        <ValidationPage />
      </MemoryRouter>
    );

    expect(await screen.findByRole('columnheader', { name: '5S vs SPY' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Replay (Minervini)' }));
    await waitFor(() => {
      expect(getValidationOverview).toHaveBeenLastCalledWith('replay_pick', 90, 'US');
    });

    expect(screen.queryByRole('columnheader', { name: '5S vs SPY' })).not.toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toBeInTheDocument();
    expect(screen.queryByText(/Replayed through|No replay picks are stored/)).not.toBeInTheDocument();
    resolveReplay({
      ...emptyOverview('US'),
      source_kind: 'replay_pick',
      benchmark_symbol: 'IVV',
      freshness: { latest_replay_as_of_date: '2026-10-29' },
    });
    expect(await screen.findByRole('columnheader', { name: '5S vs IVV' })).toBeInTheDocument();
  });
});
