import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { MemoryRouter } from 'react-router-dom';

import { renderWithProviders } from '../test/renderWithProviders';
import MarketSelector from '../components/Layout/MarketSelector';
import { MarketProvider } from '../contexts/MarketContext';
import GroupRankingsPage from './GroupRankingsPage';

// Render the page alongside the global header market selector, mirroring the
// app layout (the per-page market toggle was replaced by MarketSelector).
function renderGroupRankingsPage() {
  return renderWithProviders(
    <MemoryRouter>
      <MarketProvider>
        <MarketSelector />
        <GroupRankingsPage />
      </MarketProvider>
    </MemoryRouter>
  );
}

async function selectGlobalMarket(user, optionName) {
  fireEvent.mouseDown(screen.getByRole('combobox', { name: /market selector/i }));
  await user.click(await screen.findByRole('option', { name: optionName }));
}

const getGroupMatrix = vi.fn();
const getGroupsBootstrap = vi.fn();
const getCurrentRankings = vi.fn();
const getRankMovers = vi.fn();
const getGroupDetail = vi.fn();
const getRRGBundle = vi.fn();
const triggerCalculation = vi.fn();
const getCalculationStatus = vi.fn();
const fetchPriceHistoryBatch = vi.fn();
const runtimeState = {
  features: { tasks: false },
  runtimeReady: true,
  primaryMarket: 'HK',
  enabledMarkets: ['HK', 'US'],
  supportedMarkets: ['US', 'HK', 'IN', 'JP', 'KR', 'TW', 'CN', 'CA', 'DE', 'SG', 'AU', 'MY'],
  marketCatalog: {
    markets: [
      { code: 'US', label: 'United States', capabilities: { group_rankings: true, rrg_scopes: ['groups', 'sectors'] } },
      { code: 'HK', label: 'Hong Kong', capabilities: { group_rankings: true, rrg_scopes: ['groups', 'sectors'] } },
      { code: 'IN', label: 'India', capabilities: { group_rankings: true, rrg_scopes: ['groups', 'sectors'] } },
      { code: 'JP', label: 'Japan', capabilities: { group_rankings: true, rrg_scopes: ['groups', 'sectors'] } },
      { code: 'KR', label: 'South Korea', capabilities: { group_rankings: true, rrg_scopes: [] } },
      { code: 'TW', label: 'Taiwan', capabilities: { group_rankings: true, rrg_scopes: ['groups'] } },
      { code: 'CN', label: 'China A-shares', capabilities: { group_rankings: true, rrg_scopes: [] } },
      { code: 'CA', label: 'Canada', capabilities: { group_rankings: true, rrg_scopes: [] } },
      { code: 'DE', label: 'Germany', capabilities: { group_rankings: false, rrg_scopes: [] } },
      { code: 'SG', label: 'Singapore', capabilities: { group_rankings: false, rrg_scopes: [] } },
      { code: 'AU', label: 'Australia', capabilities: { group_rankings: false, rrg_scopes: [] } },
      { code: 'MY', label: 'Malaysia', capabilities: { group_rankings: false, rrg_scopes: [] } },
    ],
  },
};

vi.mock('../api/groups', () => ({
  getGroupMatrix: (...args) => getGroupMatrix(...args),
  getGroupsBootstrap: (...args) => getGroupsBootstrap(...args),
  getCurrentRankings: (...args) => getCurrentRankings(...args),
  getRankMovers: (...args) => getRankMovers(...args),
  getGroupDetail: (...args) => getGroupDetail(...args),
  getRRGBundle: (...args) => getRRGBundle(...args),
  triggerCalculation: (...args) => triggerCalculation(...args),
  getCalculationStatus: (...args) => getCalculationStatus(...args),
}));

vi.mock('../api/priceHistory', () => ({
  fetchPriceHistoryBatch: (...args) => fetchPriceHistoryBatch(...args),
  priceHistoryKeys: {
    batch: (symbols, period = '6mo') => ['priceHistory', 'batch', period, symbols.join(',')],
  },
  PRICE_HISTORY_STALE_TIME: 300000,
}));

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => runtimeState,
}));

vi.mock('../components/Charts/CandlestickChart', () => ({
  default: ({ symbol, priceData, compact }) => (
    <div data-testid="candlestick-chart">{`${symbol}:${priceData?.length ?? 0}:${compact ? 'compact' : 'full'}`}</div>
  ),
}));

const rankingRowFor = (market) => ({
  industry_group: `${market} Internet Services`,
  date: '2026-04-18',
  rank: 3,
  avg_rs_rating: 82.1,
  avg_rs_rating_1d: 72.75,
  avg_rs_rating_1w: 74.5,
  avg_rs_rating_1m: 38.25,
  avg_rs_rating_3m: 61.75,
  avg_rs_rating_6m: 86.25,
  median_rs_rating: 81.5,
  weighted_avg_rs_rating: 84.0,
  rs_std_dev: 3.2,
  num_stocks: 7,
  num_stocks_rs_above_80: 4,
  pct_rs_above_80: 57.14,
  top_symbol: market === 'HK' ? '0700.HK' : 'META',
  top_rs_rating: 97.0,
  rank_change_1w: 2,
  rank_change_1m: 4,
  rank_change_3m: null,
  rank_change_6m: null,
});

describe('GroupRankingsPage', () => {
  // The page lazy-loads its charts and the matrix. Importing them once here
  // lets React.lazy resolve from the module cache instead of racing findBy's
  // timeout on a cold import.
  beforeAll(() => Promise.all([
    import('../components/Charts/RRGChart'),
    import('../components/Charts/GroupChartsGrid'),
    import('../features/groups/GroupRankHistoryChart'),
    import('../features/groups/matrix/GroupMatrixPanel'),
  ]));

  beforeEach(() => {
    window.localStorage.clear();
    runtimeState.features = { tasks: false };
    runtimeState.runtimeReady = true;
    runtimeState.primaryMarket = 'HK';
    runtimeState.enabledMarkets = ['HK', 'US'];
    runtimeState.supportedMarkets = ['US', 'HK', 'IN', 'JP', 'KR', 'TW', 'CN', 'CA', 'DE', 'SG', 'AU', 'MY'];
    getGroupsBootstrap.mockReset();
    getGroupsBootstrap.mockRejectedValue(new Error('no snapshot'));
    getCurrentRankings.mockReset();
    getRankMovers.mockReset();
    getGroupDetail.mockReset();
    getRRGBundle.mockReset();
    triggerCalculation.mockReset();
    getCalculationStatus.mockReset();
    fetchPriceHistoryBatch.mockReset();

    getCurrentRankings.mockImplementation(async (_limit, market = 'US') => ({
      date: '2026-04-18',
      total_groups: 1,
      market_scope: market,
      rankings: [rankingRowFor(market)],
    }));
    getRankMovers.mockImplementation(async (period = '1w', _limit = 10, market = 'US') => ({
      period,
      market_scope: market,
      gainers: [rankingRowFor(market)],
      losers: [],
    }));
    getGroupDetail.mockResolvedValue({
      industry_group: 'Internet Services',
      current_rank: 3,
      current_avg_rs: 82.1,
      num_stocks: 7,
      top_symbol: '0700.HK',
      top_rs_rating: 97,
      history: [],
      stocks: [],
    });
    getRRGBundle.mockImplementation(async (tailWeeks = 8, _limit = 197, market = 'US') => ({
      date: '2026-04-18',
      market,
      tail_weeks: tailWeeks,
      available_scopes: ['groups'],
      payload: {
        groups: {
          date: '2026-04-18',
          market,
          scope: 'groups',
          groups: [
            {
              industry_group: `${market} Internet Services`,
              rank: 3,
              num_stocks: 7,
              avg_rs_rating: 82.1,
              quadrant: 'Leading',
              is_provisional: false,
              current: { date: '2026-04-18', x: 105.5, y: 103.2 },
              tail: [
                { date: '2026-04-11', x: 103.5, y: 101.1 },
                { date: '2026-04-18', x: 105.5, y: 103.2 },
              ],
            },
          ],
        },
        sectors: {
          date: '2026-04-18',
          market,
          scope: 'sectors',
          groups: [],
        },
      },
    }));
    getCalculationStatus.mockResolvedValue({ status: 'queued' });
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('defaults to the runtime primary market and refetches when the market filter changes', async () => {
    renderGroupRankingsPage();

    await waitFor(() => {
      expect(getCurrentRankings).toHaveBeenCalledWith(197, 'HK');
    });
    expect(getRankMovers).toHaveBeenCalledWith('1w', 10, 'HK');
    expect(await screen.findByText('HK Internet Services')).toBeInTheDocument();
    expect(screen.getByText('HK | 1 groups | 2026-04-18')).toBeInTheDocument();

    const user = userEvent.setup();
    await selectGlobalMarket(user, /United States/i);

    await waitFor(() => {
      expect(getCurrentRankings).toHaveBeenCalledWith(197, 'US');
    });
    expect(getRankMovers).toHaveBeenCalledWith('1w', 10, 'US');
    expect(await screen.findByText('US Internet Services')).toBeInTheDocument();
    expect(screen.getByText('US | 1 groups | 2026-04-18')).toBeInTheDocument();
  });

  it('shows sortable short-horizon RS columns separately from rank changes', async () => {
    getCurrentRankings.mockResolvedValue({
      date: '2026-04-18',
      total_groups: 2,
      market_scope: 'HK',
      rankings: [
        rankingRowFor('HK'),
        {
          ...rankingRowFor('HK'),
          industry_group: 'HK Semiconductors',
          rank: 1,
          avg_rs_rating_1d: 83.5,
          avg_rs_rating_1w: 84.25,
          avg_rs_rating_1m: 88.5,
          avg_rs_rating_3m: 90.25,
          avg_rs_rating_6m: 91.5,
        },
      ],
    });

    renderGroupRankingsPage();

    expect(await screen.findByText('72.8')).toBeInTheDocument();
    expect(screen.getByText('74.5')).toBeInTheDocument();
    expect(screen.getByText('38.3')).toBeInTheDocument();
    expect(screen.getByText('61.8')).toBeInTheDocument();
    expect(screen.getByText('86.3')).toBeInTheDocument();
    const table = screen.getByRole('columnheader', { name: '1M RS' }).closest('table');
    // #305: the overall RS header explains its horizon blend.
    expect(within(within(table).getByRole('columnheader', { name: 'RS' })).getByRole('button'))
      .toHaveAttribute('title', expect.stringMatching(/up to 12 months.*sort by 1M or 3M RS/i));
    const headers = within(table).getAllByRole('columnheader').map((cell) => cell.textContent.trim());
    expect(headers.slice(0, 10)).toEqual([
      'Rank',
      'Industry Group',
      'RS',
      '1D RS',
      '1W RS',
      '1M RS',
      '3M RS',
      '6M RS',
      'Med RS',
      'Wtd RS',
    ]);
    expect(headers).toContain('1M Δ');
    expect(headers).toContain('3M Δ');

    const user = userEvent.setup();
    await user.click(within(table).getByRole('button', { name: '1M RS' }));
    await user.click(within(table).getByRole('button', { name: '1M RS' }));
    expect(within(table).getAllByRole('row')[1]).toHaveTextContent('HK Semiconductors');

    await user.click(within(table).getByRole('button', { name: '3M RS' }));
    expect(within(table).getAllByRole('row')[1]).toHaveTextContent('HK Internet Services');

    await user.click(within(table).getByRole('button', { name: '6M RS' }));
    await user.click(within(table).getByRole('button', { name: '6M RS' }));
    expect(within(table).getAllByRole('row')[1]).toHaveTextContent('HK Semiconductors');
  });

  it('tints every live RS rating column on the shared score scale', async () => {
    getCurrentRankings.mockResolvedValue({
      date: '2026-04-18',
      total_groups: 2,
      market_scope: 'HK',
      rankings: [
        rankingRowFor('HK'),
        {
          ...rankingRowFor('HK'),
          industry_group: 'HK Retail',
          rank: 196,
          avg_rs_rating: 20,
          avg_rs_rating_1d: 30,
          avg_rs_rating_1w: 30.1,
          avg_rs_rating_1m: 69.9,
          avg_rs_rating_3m: 70,
          avg_rs_rating_6m: 80,
          median_rs_rating: 25,
          weighted_avg_rs_rating: 10,
          rs_std_dev: 90,
        },
      ],
    });

    renderGroupRankingsPage();

    await screen.findByText('HK Retail');
    const table = screen.getByRole('columnheader', { name: 'RS' }).closest('table');
    const rows = within(table).getAllByRole('row');
    const highCells = within(rows[1]).getAllByRole('cell');
    const boundaryCells = within(rows[2]).getAllByRole('cell');

    expect(highCells.slice(2, 10).map((cell) => cell.dataset.rsTone)).toEqual([
      'up-strong',
      'up-soft',
      'up-soft',
      'neutral',
      'neutral',
      'up-strong',
      'up-strong',
      'up-strong',
    ]);
    expect(boundaryCells.slice(2, 10).map((cell) => cell.dataset.rsTone)).toEqual([
      'down-strong',
      'down-soft',
      'neutral',
      'neutral',
      'up-soft',
      'up-strong',
      'down-soft',
      'down-strong',
    ]);
    // Translucent success/error tints from the dark test theme; text keeps its normal colour.
    const tint = (cell) => getComputedStyle(cell).backgroundColor;
    expect(tint(highCells[2])).toMatch(/^rgba\(46, 189, 133, /);
    expect(tint(highCells[3])).toMatch(/^rgba\(46, 189, 133, /);
    expect(tint(boundaryCells[2])).toMatch(/^rgba\(246, 70, 93, /);
    expect(tint(boundaryCells[3])).toMatch(/^rgba\(246, 70, 93, /);
    const opacity = (cell) => Number(tint(cell).match(/, ([\d.]+)\)$/)[1]);
    expect(opacity(highCells[2])).toBeGreaterThan(opacity(highCells[3]));
    expect(opacity(boundaryCells[2])).toBeGreaterThan(opacity(boundaryCells[3]));
    expect(tint(highCells[5])).toBe('rgba(0, 0, 0, 0)');
    expect(highCells[2]).not.toHaveStyle({ color: '#fff' });
    expect(boundaryCells[10]).not.toHaveAttribute('data-rs-tone');
  });

  it('sorts live group rankings by top stock', async () => {
    getCurrentRankings.mockResolvedValue({
      date: '2026-04-18',
      total_groups: 2,
      market_scope: 'HK',
      rankings: [
        {
          ...rankingRowFor('HK'),
          industry_group: 'HK Semiconductors',
          rank: 1,
          top_symbol: '9988.HK',
        },
        {
          ...rankingRowFor('HK'),
          industry_group: 'HK Retail',
          rank: 2,
          top_symbol: '0005.HK',
        },
      ],
    });

    renderGroupRankingsPage();

    await screen.findByText('HK Retail');
    const table = screen.getByRole('columnheader', { name: 'Top' }).closest('table');
    const user = userEvent.setup();
    await user.click(within(table).getByRole('button', { name: 'Top' }));

    expect(within(table).getAllByRole('row')[1]).toHaveTextContent('HK Retail');
  });

  it.each([
    { key: 'Enter', name: 'Enter' },
    { key: ' ', name: 'Space' },
  ])('opens live group detail from the focused row with $name', async ({ key }) => {
    renderGroupRankingsPage();

    await screen.findByText('HK Internet Services');
    const table = screen.getByRole('columnheader', { name: 'Industry Group' }).closest('table');
    const row = within(table).getAllByRole('row')[1];
    expect(row).toHaveAttribute('tabindex', '0');

    row.focus();
    fireEvent.keyDown(row, { key });

    expect(await screen.findByRole('dialog')).toHaveTextContent('HK Internet Services');
    await waitFor(() => {
      expect(getGroupDetail).toHaveBeenCalledWith('HK Internet Services', 365, 'HK');
    });
  });

  it('keeps the market filter visible on non-US load errors and hides the US-only calculation action', async () => {
    runtimeState.features = { tasks: true };
    getCurrentRankings.mockImplementation(async (_limit, market = 'US') => {
      if (market === 'HK') {
        throw new Error('HK rankings unavailable');
      }
      return {
        date: '2026-04-18',
        total_groups: 1,
        market_scope: market,
        rankings: [rankingRowFor(market)],
      };
    });

    renderGroupRankingsPage();

    expect(await screen.findByText('Error loading rankings: HK rankings unavailable')).toBeInTheDocument();
    // The global market selector stays usable from the error state.
    expect(screen.getByRole('combobox', { name: /market selector/i })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Calculate Rankings' })).not.toBeInTheDocument();

    const user = userEvent.setup();
    await selectGlobalMarket(user, /United States/i);

    await waitFor(() => {
      expect(getCurrentRankings).toHaveBeenCalledWith(197, 'US');
    });
    expect(await screen.findByText('US Internet Services')).toBeInTheDocument();
  });

  it('does not request unsupported Australia group rankings when AU is enabled', async () => {
    runtimeState.primaryMarket = 'AU';
    runtimeState.enabledMarkets = ['AU', 'US'];

    renderGroupRankingsPage();

    await waitFor(() => {
      expect(getCurrentRankings).toHaveBeenCalledWith(197, 'US');
    });
    // The header shows the global selection (AU); the page clamps its data
    // requests to a group-rankings-capable market.
    expect(getCurrentRankings).not.toHaveBeenCalledWith(197, 'AU');
  });

  it('loads bundled RRG scopes and hides unavailable scope controls', async () => {
    renderGroupRankingsPage();

    expect(await screen.findByText('HK Internet Services')).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('tab', { name: 'RRG' }));

    await waitFor(() => {
      expect(getRRGBundle).toHaveBeenCalledWith(8, 197, 'HK');
    });
    expect(await screen.findByText(/Relative Rotation Graph/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Sectors' })).not.toBeInTheDocument();
  });

  it('pins live RRG fallback to the fresh bootstrap ranking date', async () => {
    const snapshotRow = {
      ...rankingRowFor('HK'),
      date: '2026-03-16',
    };
    getGroupsBootstrap.mockResolvedValue({
      available: true,
      is_stale: false,
      payload: {
        rankings: {
          date: '2026-03-16',
          total_groups: 1,
          market_scope: 'HK',
          rankings: [snapshotRow],
        },
        movers: {
          period: '1w',
          market_scope: 'HK',
          gainers: [snapshotRow],
          losers: [],
        },
      },
    });

    renderGroupRankingsPage();

    expect(await screen.findByText('HK Internet Services')).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('tab', { name: '1 Month' }));

    await waitFor(() => {
      expect(getRankMovers).toHaveBeenCalledWith('1m', 10, 'HK', '2026-03-16');
    });

    await user.click(screen.getByRole('tab', { name: 'RRG' }));

    await waitFor(() => {
      expect(getRRGBundle).toHaveBeenCalledWith(8, 197, 'HK', '2026-03-16');
    });
  });

  it('does not poll the published snapshot while idle and pins RRG to its date', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const row = { ...rankingRowFor('HK'), date: '2026-04-09' };
    getGroupsBootstrap.mockResolvedValue({
      available: true,
      is_stale: false,
      payload: {
        rankings: {
          date: '2026-04-09',
          total_groups: 1,
          market_scope: 'HK',
          rankings: [row],
        },
        movers: {
          period: '1w',
          market_scope: 'HK',
          gainers: [row],
          losers: [],
        },
      },
    });

    const { unmount } = renderGroupRankingsPage();
    expect(await screen.findByText('HK | 1 groups | 2026-04-09')).toBeInTheDocument();

    // End-of-day data: an open page does not refetch on a timer.
    await act(async () => {
      await vi.advanceTimersByTimeAsync(120_000);
    });
    expect(getGroupsBootstrap).toHaveBeenCalledTimes(1);

    const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
    await user.click(screen.getByRole('tab', { name: 'RRG' }));
    await waitFor(() => {
      expect(getRRGBundle).toHaveBeenCalledWith(8, 197, 'HK', '2026-04-09');
    });

    unmount();
    vi.useRealTimers();
  });

  it('refreshes bootstrap before date-pinned queries after a calculation completes', async () => {
    runtimeState.features = { tasks: true };
    runtimeState.primaryMarket = 'US';
    runtimeState.enabledMarkets = ['US'];
    const bootstrapFor = (snapshotDate) => {
      const row = { ...rankingRowFor('US'), date: snapshotDate };
      return {
        available: true,
        is_stale: false,
        payload: {
          rankings: {
            date: snapshotDate,
            total_groups: 1,
            market_scope: 'US',
            rankings: [row],
          },
          movers: {
            period: '1w',
            market_scope: 'US',
            gainers: [row],
            losers: [],
          },
        },
      };
    };
    getGroupsBootstrap
      .mockResolvedValueOnce(bootstrapFor('2026-04-09'))
      .mockResolvedValueOnce(bootstrapFor('2026-04-10'));
    triggerCalculation.mockResolvedValue({ task_id: 'group-task-1' });
    getCalculationStatus.mockResolvedValue({ status: 'completed' });
    getCurrentRankings.mockImplementation(async (_limit, market, asOfDate) => ({
      date: asOfDate,
      total_groups: 1,
      market_scope: market,
      rankings: [{ ...rankingRowFor(market), date: asOfDate }],
    }));

    const { queryClient } = renderGroupRankingsPage();
    expect(await screen.findByText('US | 1 groups | 2026-04-09')).toBeInTheDocument();

    queryClient.setQueryData(['groupMatrix', 'US'], { available: false });
    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Refresh' }));

    await waitFor(() => expect(getGroupsBootstrap).toHaveBeenCalledTimes(2));
    await waitFor(() => {
      expect(
        queryClient.getQueryData(['groupsBootstrap', 'US'])?.payload?.rankings?.date,
      ).toBe('2026-04-10');
    });
    expect(await screen.findByText('US | 1 groups | 2026-04-10')).toBeInTheDocument();
    expect(queryClient.getQueryState(['groupMatrix', 'US']).isInvalidated).toBe(true);
    expect(getCurrentRankings).toHaveBeenCalledWith(197, 'US', '2026-04-10');
  });

  describe('when the calculation status cannot be read', () => {
    beforeEach(() => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      runtimeState.features = { tasks: true };
      runtimeState.primaryMarket = 'US';
      runtimeState.enabledMarkets = ['US'];
      triggerCalculation.mockResolvedValue({ task_id: 'group-task-1' });
    });

    afterEach(() => {
      vi.useRealTimers();
    });

    const startCalculation = async () => {
      renderGroupRankingsPage();
      const user = userEvent.setup({ advanceTimers: vi.advanceTimersByTime });
      await user.click(await screen.findByRole('button', { name: 'Refresh' }));
    };

    it('keeps tracking through a single failed read', async () => {
      getCalculationStatus
        .mockRejectedValueOnce(new Error('network blip'))
        .mockResolvedValue({ status: 'completed' });

      await startCalculation();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(5_000);
      });

      expect(await screen.findByRole('button', { name: 'Refresh' })).toBeEnabled();
      expect(screen.queryByText(/Could not read calculation status/)).not.toBeInTheDocument();
    });

    it('stops polling and frees Refresh after three failed reads in a row', async () => {
      getCalculationStatus.mockRejectedValue(new Error('Task not found'));

      await startCalculation();
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000);
      });

      expect(await screen.findByText(/Could not read calculation status: Task not found/)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Refresh' })).toBeEnabled();
      expect(getCalculationStatus).toHaveBeenCalledTimes(3);
    });
  });

  it('uses the live latest rankings when bootstrap publication stays stale after calculation', async () => {
    runtimeState.features = { tasks: true };
    runtimeState.primaryMarket = 'US';
    runtimeState.enabledMarkets = ['US'];
    const staleRow = { ...rankingRowFor('US'), date: '2026-04-09' };
    const staleBootstrap = {
      available: true,
      is_stale: false,
      payload: {
        rankings: {
          date: '2026-04-09',
          total_groups: 1,
          market_scope: 'US',
          rankings: [staleRow],
        },
        movers: {
          period: '1w',
          market_scope: 'US',
          gainers: [staleRow],
          losers: [],
        },
      },
    };
    getGroupsBootstrap.mockResolvedValue(staleBootstrap);
    triggerCalculation.mockResolvedValue({ task_id: 'group-task-stale-bootstrap' });
    getCalculationStatus.mockResolvedValue({ status: 'completed' });
    getCurrentRankings.mockImplementation(async (_limit, market, asOfDate) => {
      const rankingDate = asOfDate ?? '2026-04-10';
      return {
        date: rankingDate,
        total_groups: 1,
        market_scope: market,
        rankings: [{ ...rankingRowFor(market), date: rankingDate }],
      };
    });

    renderGroupRankingsPage();
    expect(await screen.findByText('US | 1 groups | 2026-04-09')).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Refresh' }));

    await waitFor(() => {
      expect(getCurrentRankings).toHaveBeenCalledWith(197, 'US');
    });
    expect(await screen.findByText('US | 1 groups | 2026-04-10')).toBeInTheDocument();
  });

  it('returns from live fallback to the snapshot when a later calculation publishes', async () => {
    runtimeState.features = { tasks: true };
    runtimeState.primaryMarket = 'US';
    runtimeState.enabledMarkets = ['US'];
    const bootstrapFor = (snapshotDate) => {
      const row = { ...rankingRowFor('US'), date: snapshotDate };
      return {
        available: true,
        is_stale: false,
        payload: {
          rankings: {
            date: snapshotDate,
            total_groups: 1,
            market_scope: 'US',
            rankings: [row],
          },
          movers: {
            period: '1w',
            market_scope: 'US',
            gainers: [row],
            losers: [],
          },
        },
      };
    };
    getGroupsBootstrap
      .mockResolvedValueOnce(bootstrapFor('2026-04-09'))
      .mockResolvedValueOnce(bootstrapFor('2026-04-09'))
      .mockResolvedValueOnce(bootstrapFor('2026-04-10'));
    triggerCalculation
      .mockResolvedValueOnce({ task_id: 'group-task-stale' })
      .mockResolvedValueOnce({ task_id: 'group-task-published' });
    getCalculationStatus.mockResolvedValue({ status: 'completed' });
    getCurrentRankings.mockImplementation(async (_limit, market, asOfDate) => {
      const rankingDate = asOfDate ?? '2026-04-10';
      return {
        date: rankingDate,
        total_groups: 1,
        market_scope: market,
        rankings: [{ ...rankingRowFor(market), date: rankingDate }],
      };
    });

    const { queryClient } = renderGroupRankingsPage();
    expect(await screen.findByText('US | 1 groups | 2026-04-09')).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('button', { name: 'Refresh' }));
    await waitFor(() => {
      expect(getCurrentRankings).toHaveBeenCalledWith(197, 'US');
    });

    await user.click(screen.getByRole('button', { name: 'Refresh' }));
    await waitFor(() => expect(getGroupsBootstrap).toHaveBeenCalledTimes(3));
    await waitFor(() => {
      expect(
        queryClient.getQueryData(['groupsBootstrap', 'US'])?.payload?.rankings?.date,
      ).toBe('2026-04-10');
    });

    await user.click(screen.getByRole('tab', { name: 'RRG' }));
    await waitFor(() => {
      expect(getRRGBundle).toHaveBeenCalledWith(8, 197, 'US', '2026-04-10');
    });
  });

  it('hides RRG for group-ranking markets without RRG capability', async () => {
    runtimeState.primaryMarket = 'KR';
    runtimeState.enabledMarkets = ['KR'];

    renderGroupRankingsPage();

    expect(await screen.findByText('KR Internet Services')).toBeInTheDocument();
    expect(screen.queryByRole('tab', { name: 'RRG' })).not.toBeInTheDocument();
    expect(getRRGBundle).not.toHaveBeenCalled();
  });

  it('loads batch price history when the Charts tab is opened in the group modal', async () => {
    getGroupDetail.mockResolvedValueOnce({
      industry_group: 'HK Internet Services',
      current_rank: 3,
      current_avg_rs: 82.1,
      num_stocks: 2,
      top_symbol: '0700.HK',
      top_rs_rating: 97,
      history: [],
      stocks: [{ symbol: '0700.HK' }, { symbol: '9988.HK' }],
    });
    fetchPriceHistoryBatch.mockResolvedValueOnce({
      data: {
        '0700.HK': [{ date: '2026-04-18', open: 500, high: 510, low: 495, close: 505, volume: 1000 }],
        '9988.HK': [{ date: '2026-04-18', open: 100, high: 101, low: 99, close: 100.5, volume: 2000 }],
      },
      missing: [],
    });

    renderGroupRankingsPage();

    const user = userEvent.setup();
    await user.click(await screen.findByText('HK Internet Services'));

    expect(await screen.findByRole('tab', { name: 'Charts (2)' })).toBeInTheDocument();
    await user.click(screen.getByRole('tab', { name: 'Charts (2)' }));

    await waitFor(() => {
      expect(fetchPriceHistoryBatch).toHaveBeenCalledWith(['0700.HK', '9988.HK'], '6mo');
    });
    expect(await screen.findByText('0700.HK:1:compact')).toBeInTheDocument();
    expect(await screen.findByText('9988.HK:1:compact')).toBeInTheDocument();
  });

  it('shows an inline error state when the Charts tab batch fetch fails', async () => {
    getGroupDetail.mockResolvedValueOnce({
      industry_group: 'HK Internet Services',
      current_rank: 3,
      current_avg_rs: 82.1,
      num_stocks: 1,
      top_symbol: '0700.HK',
      top_rs_rating: 97,
      history: [],
      stocks: [{ symbol: '0700.HK' }],
    });
    fetchPriceHistoryBatch.mockRejectedValueOnce(new Error('batch failed'));

    renderGroupRankingsPage();

    const user = userEvent.setup();
    await user.click(await screen.findByText('HK Internet Services'));
    await user.click(await screen.findByRole('tab', { name: 'Charts (1)' }));

    expect(await screen.findByText('Failed to load group charts')).toBeInTheDocument();
    expect(screen.getByText('batch failed')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Retry' })).toBeInTheDocument();
  });

  it('keeps Matrix reachable when rankings fail and RRG is unavailable', async () => {
    getCurrentRankings.mockRejectedValue(new Error('ranking failure'));
    getGroupMatrix.mockResolvedValue({ available: false, reason: 'missing_ibd_mappings' });
    renderGroupRankingsPage();
    expect(await screen.findByText(/Error loading rankings: ranking failure/)).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Matrix' })).toBeInTheDocument();
    expect(getGroupMatrix).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('tab', { name: 'Matrix' }));
    expect(await screen.findByText(/IBD classifications are not available/)).toBeInTheDocument();
  });
});
