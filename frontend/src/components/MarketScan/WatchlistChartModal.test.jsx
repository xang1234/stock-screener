import { fireEvent, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { renderWithProviders } from '../../test/renderWithProviders';
import WatchlistChartModal from './WatchlistChartModal';

const api = vi.hoisted(() => ({
  fetchPriceHistory: vi.fn(),
  prefetchPriceHistoryBatch: vi.fn(),
  getChartData: vi.fn(),
  getStockFundamentals: vi.fn(),
  prefetchFundamentalsBatch: vi.fn(),
  getGroupDetail: vi.fn(),
}));

vi.mock('../../api/priceHistory', () => ({
  fetchPriceHistory: api.fetchPriceHistory,
  prefetchPriceHistoryBatch: api.prefetchPriceHistoryBatch,
  priceHistoryKeys: { symbol: (symbol, period) => ['priceHistory', symbol, period] },
}));
vi.mock('../../api/stocks', () => ({
  getChartData: api.getChartData,
  getStockFundamentals: api.getStockFundamentals,
  prefetchFundamentalsBatch: api.prefetchFundamentalsBatch,
}));
vi.mock('../../api/groups', () => ({ getGroupDetail: api.getGroupDetail }));
vi.mock('../Charts/CandlestickChart', () => ({ default: () => null }));
vi.mock('../Scan/StockMetricsSidebar', () => ({ default: () => null }));
vi.mock('../Scan/PeerComparisonModal', () => ({ default: () => null }));
vi.mock('../common/AddToWatchlistMenu', () => ({ default: () => null }));

const SYMBOLS = Array.from({ length: 21 }, (_, i) => `S${i}`);
const chartDataCalls = (symbol) => api.getChartData.mock.calls.filter(([s]) => s === symbol).length;

describe('WatchlistChartModal prefetch', () => {
  beforeEach(() => {
    Object.values(api).forEach((fn) => fn.mockReset());
    api.getChartData.mockImplementation(async (symbol) => ({
      symbol,
      ibd_industry_group: `Group ${symbol}`,
      ibd_group_rank: 5,
    }));
    api.getStockFundamentals.mockResolvedValue({});
  });

  it('batches neighbour prefetches and keeps keyboard stepping on cached data', async () => {
    renderWithProviders(
      <WatchlistChartModal open onClose={vi.fn()} initialSymbol="S10" symbols={SYMBOLS} />,
    );

    expect(await screen.findByText('Group S10')).toBeInTheDocument();
    await waitFor(() => expect(chartDataCalls('S9')).toBe(1));
    const neighbours = ['S11', 'S12', 'S13', 'S14', 'S15', 'S5', 'S6', 'S7', 'S8', 'S9'];
    expect(api.prefetchPriceHistoryBatch.mock.calls).toEqual([[expect.anything(), neighbours, '6mo']]);
    expect(api.prefetchFundamentalsBatch.mock.calls).toEqual([[expect.anything(), neighbours]]);
    expect(api.fetchPriceHistory).not.toHaveBeenCalled();
    expect(api.getStockFundamentals.mock.calls.map(([s]) => s)).toEqual(['S10']);
    expect(api.getChartData.mock.calls.map(([s]) => s).sort())
      .toEqual(['S10', 'S11', 'S12', 'S13', 'S9']);

    fireEvent.keyDown(window, { key: ' ' });

    expect(await screen.findByText('Group S11')).toBeInTheDocument();
    await waitFor(() => expect(chartDataCalls('S14')).toBe(1));
    expect(chartDataCalls('S11')).toBe(1);
  });
});
