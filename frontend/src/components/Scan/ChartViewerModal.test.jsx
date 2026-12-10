import { screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { renderWithProviders } from '../../test/renderWithProviders';
import ChartViewerModal from './ChartViewerModal';

const api = vi.hoisted(() => ({
  getSingleResult: vi.fn(),
  getGroupDetail: vi.fn(),
  getStockFundamentals: vi.fn(),
  prefetchPriceHistoryBatch: vi.fn(),
  prefetchFundamentalsBatch: vi.fn(),
}));

vi.mock('../../api/scans', () => ({
  getAllFilteredSymbols: vi.fn(),
  getSetupDetails: vi.fn(),
  getSingleResult: api.getSingleResult,
  queryScanSymbols: vi.fn(),
}));
vi.mock('../../api/priceHistory', () => ({
  prefetchPriceHistoryBatch: api.prefetchPriceHistoryBatch,
}));
vi.mock('../../api/stocks', () => ({
  getStockFundamentals: api.getStockFundamentals,
  prefetchFundamentalsBatch: api.prefetchFundamentalsBatch,
}));
vi.mock('../../api/groups', () => ({ getGroupDetail: api.getGroupDetail }));
vi.mock('../Charts/CandlestickChart', () => ({ default: () => null }));
vi.mock('./StockMetricsSidebar', () => ({ default: () => null }));
vi.mock('./PeerComparisonModal', () => ({ default: () => null }));
vi.mock('./SetupEngineDrawer', () => ({ default: () => null }));
vi.mock('../common/AddToWatchlistMenu', () => ({ default: () => null }));

const SYMBOLS = Array.from({ length: 12 }, (_, i) => `S${i}`);
const row = (symbol, extra = {}) => ({
  symbol,
  market: 'US',
  ibd_industry_group: `Group ${symbol}`,
  ibd_group_rank: 7,
  ...extra,
});

const renderModal = (currentPageResults) => renderWithProviders(
  <ChartViewerModal
    open
    onClose={vi.fn()}
    initialSymbol="S0"
    scanId="scan-1"
    navigationSymbolsOverride={SYMBOLS}
    currentPageResults={currentPageResults}
  />,
);

describe('ChartViewerModal prefetch', () => {
  beforeEach(() => {
    Object.values(api).forEach((fn) => fn.mockReset());
    api.getStockFundamentals.mockResolvedValue({});
    api.getSingleResult.mockImplementation(async (_scanId, symbol) => row(symbol));
    api.getGroupDetail.mockResolvedValue({ current_rank: 42 });
  });

  it('reuses current-page rows and their group rank instead of refetching them', async () => {
    renderModal(SYMBOLS.map((symbol) => row(symbol)));

    await waitFor(() => expect(api.prefetchPriceHistoryBatch).toHaveBeenCalled());
    expect(screen.getByText('7')).toBeInTheDocument();
    expect(api.getSingleResult).not.toHaveBeenCalled();
    expect(api.getGroupDetail).not.toHaveBeenCalled();
  });

  it('falls back to the group detail when the row has no group rank', async () => {
    renderModal(SYMBOLS.map((symbol) => row(symbol, { ibd_group_rank: null })));

    expect(await screen.findByText('42')).toBeInTheDocument();
    expect(api.getGroupDetail).toHaveBeenCalledWith('Group S0', 1, 'US');
  });

  it('keeps showing the row rank while a neighbour loads the same group fallback', async () => {
    api.getGroupDetail.mockReturnValue(new Promise(() => {}));
    renderModal([
      row('S0', { ibd_industry_group: 'Shared' }),
      row('S1', { ibd_industry_group: 'Shared', ibd_group_rank: null }),
    ]);

    await waitFor(() => expect(api.getGroupDetail).toHaveBeenCalledWith('Shared', 1, 'US'));
    expect(screen.getByText('7')).toBeInTheDocument();
  });

  it('fetches single results only for neighbours that are not on the page', async () => {
    renderModal(SYMBOLS.slice(0, 3).map((symbol) => row(symbol)));

    await waitFor(() => expect(api.getSingleResult).toHaveBeenCalledTimes(3));
    expect(api.getSingleResult.mock.calls.map(([, symbol]) => symbol).sort())
      .toEqual(['S3', 'S4', 'S5']);
  });
});
