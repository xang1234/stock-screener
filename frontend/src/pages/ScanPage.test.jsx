import { StrictMode, useState } from 'react';
import { MemoryRouter, useSearchParams } from 'react-router-dom';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import userEvent from '@testing-library/user-event';

import ScanPage from './ScanPage';
import { DEFAULT_SCAN_DEFAULTS } from '../constants/scanDefaults';
import * as scanApi from '../api/scans';
import * as watchlistApi from '../api/userWatchlists';
import { postThemeEvents } from '../api/telemetry';
import {
  recordThemeEvent,
  selectTheme,
  themeMeasurementClient,
} from '../features/themes/measurement/themeSession';
import { scanSymbolsPath } from '../features/scan/universeSelection';
import { renderWithProviders } from '../test/renderWithProviders';

const runtimeState = {
  runtimeReady: false,
  scanDefaults: DEFAULT_SCAN_DEFAULTS,
  universeOptions: null,
  features: {},
};
const useRuntimeActivityMock = vi.hoisted(() => vi.fn());
const filterPresetsState = vi.hoisted(() => ({ presets: [] }));
const CAPABILITY_TRANSITION_TIMEOUT = 10_000;
const STALE_TAIL_WARNING = {
  code: 'market_data_stale_tail_omitted',
  message: 'Omitted 1 stale symbol from this scan (99.00% fresh).',
  omitted_symbols: ['LHSW'],
  omitted_count: 1,
};

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => runtimeState,
}));

// null by default, like the context without a provider; tests set a market.
const marketState = vi.hoisted(() => ({ selectedMarket: null }));
vi.mock('../contexts/MarketContext', async (importOriginal) => ({
  ...(await importOriginal()),
  useMarket: () => ({
    selectedMarket: marketState.selectedMarket,
    setSelectedMarket: () => {},
    selectableMarkets: [],
    marketLabel: (code) => code,
  }),
}));

vi.mock('../hooks/useRuntimeActivity', () => ({
  useRuntimeActivity: (...args) => useRuntimeActivityMock(...args),
}));

vi.mock('../contexts/StrategyProfileContext', () => ({
  useStrategyProfileData: () => ({
    activeProfileDetail: null,
  }),
}));

vi.mock('../hooks/useFilterPresets', () => ({
  useFilterPresets: () => ({
    presets: filterPresetsState.presets,
    isLoading: false,
    createPresetAsync: vi.fn(),
    updatePresetAsync: vi.fn(),
    deletePreset: vi.fn(),
    isCreating: false,
    isUpdating: false,
  }),
}));

vi.mock('../api/scans', () => ({
  createScan: vi.fn(),
  getScanBootstrap: vi.fn(),
  getScanStatus: vi.fn(),
  queryScanResults: vi.fn(),
  getUniverseStats: vi.fn().mockResolvedValue({
    active: 321,
    sp500: 500,
    by_exchange: {
      NYSE: 100,
      NASDAQ: 200,
      AMEX: 21,
    },
  }),
  exportScanResultsQuery: vi.fn(),
  getScans: vi.fn().mockResolvedValue({ scans: [] }),
  cancelScan: vi.fn(),
  getFilterOptions: vi.fn(),
  refreshScanCache: vi.fn(),
}));

vi.mock('../api/telemetry', () => ({
  postThemeEvents: vi.fn(async () => ({ status: 'stored' })),
}));

// jsdom has no layout, so the real virtualizer renders no result rows.
vi.mock('@tanstack/react-virtual', () => ({
  useVirtualizer: ({ count }) => ({
    getVirtualItems: () => Array.from({ length: count }, (_, index) => ({
      index, start: index * 32, end: (index + 1) * 32, size: 32, key: index,
    })),
    getTotalSize: () => count * 32,
    measure: () => {},
  }),
}));

vi.mock('../components/Scan/ChartViewerModalLazy', () => ({
  default: ({ open, initialSymbol }) => (open ? <div>Chart {initialSymbol}</div> : null),
}));

vi.mock('../api/userWatchlists', async (importOriginal) => ({
  ...(await importOriginal()),
  getWatchlists: vi.fn(),
  getWatchlistData: vi.fn(),
  getWatchlistSymbols: vi.fn(),
}));

beforeEach(() => {
  window.history.replaceState(null, '', '/scan');
  vi.clearAllMocks();
  runtimeState.runtimeReady = false;
  runtimeState.scanDefaults = DEFAULT_SCAN_DEFAULTS;
  runtimeState.universeOptions = null;
  runtimeState.features = {};
  filterPresetsState.presets = [];
  marketState.selectedMarket = null;
  useRuntimeActivityMock.mockReset();
  // clearAllMocks keeps queued *Once values; a test that times out before
  // consuming them must not leak them into the next test.
  scanApi.createScan.mockReset();
  scanApi.getScans.mockReset();
  scanApi.getScanStatus.mockReset();
  useRuntimeActivityMock.mockReturnValue({
    data: {
      bootstrap: {},
      summary: { active_market_count: 0, active_markets: [], status: 'idle' },
      markets: [],
    },
  });
  scanApi.getScanBootstrap.mockRejectedValue(new Error('no snapshot'));
  scanApi.getScanStatus.mockResolvedValue({ status: 'completed' });
  scanApi.queryScanResults.mockResolvedValue({ total: 0, results: [] });
  scanApi.getFilterOptions.mockResolvedValue({
    ibd_industries: [],
    gics_sectors: [],
    ratings: [],
  });
  scanApi.getScans.mockResolvedValue({ scans: [] });
});

describe('ScanPage', () => {
  it('turns a URL-safe Social selection into a custom scan universe', async () => {
    runtimeState.runtimeReady = true;
    window.history.replaceState(null, '', '/scan?market=HK&symbols=0700%2C9988');
    scanApi.createScan.mockResolvedValueOnce({ scan_id: 'social-scan', status: 'queued' });

    renderWithProviders(<ScanPage />);

    expect(await screen.findByText('Selected symbols: 2')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(scanApi.createScan.mock.calls[0][0]).toEqual(
      expect.objectContaining({
        universe_def: { type: 'custom', symbols: ['0700', '9988'] },
      })
    ));
  });

  const pickWatchlist = async (user, name) => {
    await user.click(await screen.findByRole('combobox', { name: 'Market' }));
    await user.click(await screen.findByRole('option', { name: 'Watchlist' }));
    await user.click(await screen.findByRole('combobox', { name: 'Watchlist' }));
    if (name) {
      await user.click(await screen.findByRole('option', { name }));
    }
  };

  it('scans a saved watchlist as a custom universe sent in the request body', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    watchlistApi.getWatchlists.mockResolvedValue({
      watchlists: [{ id: 7, name: 'Leaders' }, { id: 8, name: 'Laggards' }],
      total: 2,
    });
    watchlistApi.getWatchlistSymbols.mockResolvedValue({ symbols: ['NVDA', '0700.HK', 'ANET'] });
    scanApi.createScan.mockResolvedValueOnce({ scan_id: 'watchlist-scan', status: 'queued' });

    renderWithProviders(<ScanPage />);
    await pickWatchlist(user, 'Leaders');

    expect(await screen.findByText('3 stocks')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Scan' }));

    await waitFor(() => expect(scanApi.createScan.mock.calls[0][0]).toEqual(
      expect.objectContaining({
        universe_def: { type: 'custom', symbols: ['NVDA', '0700.HK', 'ANET'] },
      })
    ));
    expect(watchlistApi.getWatchlistSymbols).toHaveBeenCalledWith(7);
    expect(watchlistApi.getWatchlistData).not.toHaveBeenCalled();
    expect(window.location.search).toBe('');
  });

  it('drops a selected watchlist that was deleted elsewhere', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    watchlistApi.getWatchlists.mockResolvedValue({ watchlists: [{ id: 7, name: 'Leaders' }], total: 1 });
    watchlistApi.getWatchlistSymbols.mockResolvedValue({ symbols: ['NVDA'] });

    const { queryClient } = renderWithProviders(<ScanPage />);
    await pickWatchlist(user, 'Leaders');
    expect(await screen.findByText('1 stocks')).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Watchlist' })).toHaveTextContent('Leaders');

    watchlistApi.getWatchlists.mockResolvedValue({ watchlists: [{ id: 8, name: 'Laggards' }], total: 1 });
    await act(() => queryClient.invalidateQueries({ queryKey: ['userWatchlists'] }));

    await waitFor(() => expect(screen.getByRole('button', { name: 'Scan' })).toBeDisabled());
    expect(screen.getByText('...')).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Watchlist' })).not.toHaveTextContent('Leaders');
  });

  it.each([
    ['there are none', () => watchlistApi.getWatchlists.mockResolvedValue({ watchlists: [], total: 0 }), 'No watchlists yet'],
    ['the list fails to load', () => watchlistApi.getWatchlists.mockRejectedValue(new Error('down')), 'Could not load watchlists'],
  ])('shows a disabled hint when %s', async (_, arrange, hint) => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    arrange();

    renderWithProviders(<ScanPage />);
    await pickWatchlist(user);

    expect(await screen.findByRole('option', { name: hint })).toHaveAttribute('aria-disabled', 'true');
    await user.keyboard('{Escape}');
    expect(await screen.findByRole('button', { name: 'Scan' })).toBeDisabled();
  });

  it('never offers to refresh the Watchlist pseudo-market', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    watchlistApi.getWatchlists.mockResolvedValue({ watchlists: [{ id: 7, name: 'Leaders' }], total: 1 });
    watchlistApi.getWatchlistSymbols.mockResolvedValue({ symbols: ['NVDA'] });
    scanApi.createScan.mockRejectedValueOnce({
      response: {
        status: 409,
        data: { detail: { code: 'market_data_stale', message: 'Some symbols have no market.' } },
      },
      message: 'Request failed with status code 409',
    });

    renderWithProviders(<ScanPage />);
    await pickWatchlist(user, 'Leaders');
    await user.click(await screen.findByRole('button', { name: 'Scan' }));

    expect(await screen.findByText('Error: Some symbols have no market.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /refresh .* data/i })).not.toBeInTheDocument();
  });

  it('shows a plain-string rejection of a watchlist scan as its text', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    watchlistApi.getWatchlists.mockResolvedValue({ watchlists: [{ id: 7, name: 'Leaders' }], total: 1 });
    watchlistApi.getWatchlistSymbols.mockResolvedValue({ symbols: ['ZZZZ'] });
    scanApi.createScan.mockRejectedValueOnce({
      response: {
        status: 400,
        data: { detail: 'None of the requested symbols are in the active stock universe.' },
      },
      message: 'Request failed with status code 400',
    });

    renderWithProviders(<ScanPage />);
    await pickWatchlist(user, 'Leaders');
    await user.click(await screen.findByRole('button', { name: 'Scan' }));

    expect(
      await screen.findByText('Error: None of the requested symbols are in the active stock universe.')
    ).toBeInTheDocument();
  });

  it('caps a Social selection at the 2000-symbol custom universe limit', async () => {
    runtimeState.runtimeReady = true;
    const symbols = Array.from({ length: 2001 }, (_, index) => `S${index}`).join(',');
    window.history.replaceState(null, '', `/scan?symbols=${symbols}`);

    renderWithProviders(<ScanPage />);

    expect(await screen.findByText('Selected symbols: 2000')).toBeInTheDocument();
  });

  describe('a symbol list handed over by reference', () => {
    const hkSymbols = Array.from({ length: 400 }, (_, index) => `${String(index).padStart(4, '0')}.HK`);
    const openHandoff = () => window.history.replaceState(null, '', scanSymbolsPath('HK', hkSymbols));

    beforeEach(() => {
      sessionStorage.clear();
      runtimeState.runtimeReady = true;
      runtimeState.scanDefaults = { ...DEFAULT_SCAN_DEFAULTS, universe: 'nyse', screeners: ['canslim'] };
    });
    afterEach(() => vi.restoreAllMocks());

    it('applies the list only while the header market matches the one it was handed over for', async () => {
      marketState.selectedMarket = 'US';
      openHandoff();
      scanApi.createScan.mockResolvedValueOnce({ scan_id: 'theme-scan', status: 'queued' });
      const { rerender } = renderWithProviders(<ScanPage />);
      const selectMarket = (market, { rewrite = true } = {}) => {
        if (rewrite) window.history.replaceState(null, '', `/scan${window.location.search.replace(/market=\w+/, `market=${market}`)}`);
        marketState.selectedMarket = market;
        rerender(<ScanPage />);
      };

      selectMarket('HK', { rewrite: false });
      expect(await screen.findByText('Selected symbols: 400')).toBeInTheDocument();

      selectMarket('US');
      expect(await screen.findByText(/belongs to another market/)).toBeInTheDocument();
      expect(screen.queryByText(/Selected symbols/)).not.toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Scan' })).toBeDisabled();
      fireEvent.click(screen.getByRole('button', { name: 'Scan' }));
      expect(scanApi.createScan).not.toHaveBeenCalled();

      selectMarket('HK');
      expect(await screen.findByText('Selected symbols: 400')).toBeInTheDocument();
      expect(screen.queryByText(/belongs to another market/)).not.toBeInTheDocument();
      await waitFor(() => expect(screen.getByRole('button', { name: 'Scan' })).toBeEnabled());
      fireEvent.click(screen.getByRole('button', { name: 'Scan' }));
      await waitFor(() => expect(scanApi.createScan).toHaveBeenCalledTimes(1));
      expect(scanApi.createScan.mock.calls[0][0].universe_def).toEqual({ type: 'custom', symbols: hkSymbols });
    });

    it('keeps a cleared symbols_ref cleared when switching markets through router search params', async () => {
      function RoutedScan({ initialMarket }) {
        const [searchParams, setSearchParams] = useSearchParams();
        const [market, setMarket] = useState(initialMarket);
        marketState.selectedMarket = market;
        const switchMarket = (nextMarket) => {
          const next = new URLSearchParams(searchParams);
          next.set('market', nextMarket);
          setSearchParams(next, { replace: true });
          setMarket(nextMarket);
        };
        return (
          <>
            <button type="button" onClick={() => switchMarket('US')}>Switch US</button>
            <button type="button" onClick={() => switchMarket('HK')}>Switch HK</button>
            <ScanPage />
          </>
        );
      }

      const handoffPath = scanSymbolsPath('HK', hkSymbols);
      const first = renderWithProviders(
        <MemoryRouter initialEntries={[handoffPath]}>
          <RoutedScan initialMarket="HK" />
        </MemoryRouter>,
      );

      expect(await screen.findByText('Selected symbols: 400')).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Switch US' }));
      expect(await screen.findByText(/belongs to another market/)).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
      expect(screen.queryByText(/belongs to another market/)).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole('button', { name: 'Switch HK' }));
      await waitFor(() => expect(screen.getByRole('button', { name: 'Scan' })).toBeEnabled());
      expect(screen.queryByText(/Selected symbols/)).not.toBeInTheDocument();
      expect(screen.queryByText(/belongs to another market/)).not.toBeInTheDocument();
      first.unmount();

      renderWithProviders(
        <MemoryRouter initialEntries={[scanSymbolsPath('HK', hkSymbols)]}>
          <RoutedScan initialMarket="HK" />
        </MemoryRouter>,
      );
      const chip = await screen.findByText('Selected symbols: 400');
      const deleteIcon = chip.closest('.MuiChip-root').querySelector('.MuiChip-deleteIcon');
      fireEvent.click(deleteIcon);
      expect(screen.queryByText(/Selected symbols/)).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole('button', { name: 'Switch US' }));
      await waitFor(() => expect(screen.getByRole('button', { name: 'Scan' })).toBeEnabled());
      expect(screen.queryByText(/belongs to another market/)).not.toBeInTheDocument();
    });

    it('loads the list without scanning it, then scans it with the chosen strategy', async () => {
      openHandoff();
      scanApi.createScan.mockResolvedValueOnce({ scan_id: 'theme-scan', status: 'queued' });

      renderWithProviders(<ScanPage />);

      expect(await screen.findByText('Selected symbols: 400')).toBeInTheDocument();
      expect(scanApi.createScan).not.toHaveBeenCalled();
      fireEvent.click(screen.getByRole('button', { name: 'Scan' }));
      await waitFor(() => expect(scanApi.createScan.mock.calls[0][0]).toEqual(expect.objectContaining({
        universe_def: { type: 'custom', symbols: hkSymbols },
        screeners: ['canslim'],
      })));
    });

    it.each([
      ['expired', () => {
        const stored = JSON.parse(sessionStorage.getItem('scan.symbolHandoff.v1'));
        sessionStorage.setItem('scan.symbolHandoff.v1', JSON.stringify({ ...stored, expiresAt: Date.now() - 1 }));
      }, /expired/],
      ['for another market', () => {
        window.history.replaceState(null, '', window.location.search.replace('market=HK', 'market=US'));
      }, /another market/],
      ['gone', () => sessionStorage.clear(), /no longer available/],
      ['unreadable', () => vi.spyOn(Storage.prototype, 'getItem').mockImplementation(() => {
        throw new DOMException('blocked', 'SecurityError');
      }), /blocked/],
    ])('scans nothing when the list is %s, until the user clears it', async (_, arrange, message) => {
      openHandoff();
      arrange();

      renderWithProviders(<ScanPage />);

      expect(await screen.findByText(message)).toBeInTheDocument();
      expect(screen.getByRole('button', { name: 'Scan' })).toBeDisabled();
      expect(screen.queryByText(/Selected symbols/)).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole('button', { name: 'Clear' }));
      expect(screen.queryByText(message)).not.toBeInTheDocument();
      expect(window.location.search).not.toContain('symbols_ref');
      await waitFor(() => expect(screen.getByRole('button', { name: 'Scan' })).toBeEnabled());
      expect(scanApi.createScan).not.toHaveBeenCalled();
    });
  });

  it('renders without a temporal-dead-zone crash before runtime bootstrap completes', () => {
    renderWithProviders(<ScanPage />);

    expect(screen.getByRole('status')).toHaveTextContent('Loading scan');
  });

  it('hydrates scan controls from runtime scan defaults', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      universe: 'all',
      screeners: ['custom'],
      composite_method: 'maximum',
      criteria: {
        include_vcp: false,
        custom_filters: {
          ...DEFAULT_SCAN_DEFAULTS.criteria.custom_filters,
          price_min: 123,
        },
      },
    };

    renderWithProviders(<ScanPage />);

    await waitFor(() => {
      expect(screen.getByDisplayValue('123')).toBeInTheDocument();
    });
    await waitFor(() => {
      expect(screen.getByRole('checkbox', { name: /vcp/i })).not.toBeChecked();
    });
  });

  describe('market-scoped scan bootstrap', () => {
    const marketBootstrap = (market, { scanId = `${market}-scan`, recentScans } = {}) => ({
      is_stale: false,
      published_at: new Date().toISOString(),
      payload: {
        market,
        universe_stats: { active: 1 },
        recent_scans: recentScans ?? { scans: [{ scan_id: scanId, status: 'completed' }] },
        selected_scan: { scan_id: scanId, status: 'completed' },
        selected_scan_status: { status: 'completed' },
        filter_options: { ibd_industries: [], gics_sectors: [], ratings: [] },
        results_page: {
          scan_id: scanId,
          total: 1,
          results: [{ symbol: 'NVDA', company_name: 'NVIDIA', composite_score: 98, current_price: 900 }],
        },
      },
    });

    beforeEach(() => {
      runtimeState.runtimeReady = true;
    });

    it('requests the selected market and seeds its scan history from the snapshot', async () => {
      marketState.selectedMarket = 'HK';
      scanApi.getScanBootstrap.mockResolvedValue(marketBootstrap('HK'));

      const { queryClient } = renderWithProviders(<ScanPage />);

      await waitFor(() => {
        expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
      });
      expect(scanApi.getScanBootstrap).toHaveBeenCalledWith(null, 'HK');
      expect(queryClient.getQueryData(['scanHistory', 'HK'])).toEqual({
        scans: [{ scan_id: 'HK-scan', status: 'completed' }],
      });
      // A freshly published list is used as is: no duplicate history request.
      expect(scanApi.getScans).not.toHaveBeenCalled();
    });

    it('does not seed history from an explicit scan snapshot', async () => {
      marketState.selectedMarket = 'US';
      const liveHistory = { scans: [{ scan_id: 'us-old', status: 'completed' }, { scan_id: 'us-new', status: 'queued' }] };
      scanApi.getScans.mockResolvedValue(liveHistory);
      scanApi.getScanBootstrap.mockImplementation(async (scanId) => (
        scanId
          // Explicit variants never go stale, so their lists can be old.
          ? marketBootstrap('US', { scanId, recentScans: { scans: [{ scan_id: 'us-old', status: 'completed' }] } })
          : { ...marketBootstrap('US'), is_stale: true }
      ));

      const { queryClient } = renderWithProviders(<ScanPage />);

      await waitFor(() => {
        expect(scanApi.getScanBootstrap).toHaveBeenCalledWith('us-old');
      });
      await waitFor(() => {
        expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
      });
      expect(queryClient.getQueryData(['scanHistory', 'US'])).toEqual(liveHistory);
    });
  });

  it('renders completed scan results flow with filter panel', async () => {
    runtimeState.runtimeReady = true;
    scanApi.getScanBootstrap.mockResolvedValue({
      is_stale: false,
      payload: {
        universe_stats: {
          active: 321,
          sp500: 500,
          by_exchange: { NYSE: 100, NASDAQ: 200, AMEX: 21 },
        },
        recent_scans: {
          scans: [
            {
              scan_id: 'scan-1',
              status: 'completed',
              created_at: '2026-04-09T00:00:00Z',
            },
          ],
        },
        selected_scan: {
          scan_id: 'scan-1',
          status: 'completed',
        },
        selected_scan_status: {
          status: 'completed',
        },
        filter_options: {
          ibd_industries: ['Semiconductors'],
          gics_sectors: ['Technology'],
          ratings: ['Buy'],
        },
        results_page: {
          scan_id: 'scan-1',
          total: 1,
          results: [
            {
              symbol: 'NVDA',
              company_name: 'NVIDIA',
              composite_score: 98,
              minervini_score: 92,
              current_price: 900,
              stage: 2,
            },
          ],
        },
      },
    });
    scanApi.getFilterOptions.mockResolvedValue({
      ibd_industries: ['Semiconductors'],
      gics_sectors: ['Technology'],
      ratings: ['Buy'],
    });

    const { queryClient } = renderWithProviders(<ScanPage />);

    await waitFor(() => {
      expect(scanApi.getScanBootstrap).toHaveBeenCalledTimes(1);
    });

    await waitFor(() => {
      expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
    });
    expect(screen.getByText('Filters')).toBeInTheDocument();
    // History is read per market (['scanHistory', market]); the global
    // bootstrap list must not be cached (and persisted) under an unread key.
    expect(queryClient.getQueryCache().find({ queryKey: ['scanHistory'], exact: true })).toBeUndefined();
  });

  it('sanitizes a capable survivor query before showing results from a legacy scan', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    filterPresetsState.presets = [{
      id: 'correction-survivors-live',
      name: 'Correction Survivors',
      filters: { correctionSurvivor: true },
      sort_by: 'resilience_score',
      sort_order: 'desc',
    }];
    scanApi.getScans.mockResolvedValue({
      scans: [
        {
          scan_id: 'scan-capable',
          status: 'completed',
          started_at: '2026-08-21T20:00:00Z',
          trigger_source: 'manual',
          passed_stocks: 1,
          total_stocks: 1,
          universe_def: { type: 'market', market: 'US' },
        },
        {
          scan_id: 'scan-legacy',
          status: 'completed',
          started_at: '2026-08-20T20:00:00Z',
          trigger_source: 'manual',
          passed_stocks: 1,
          total_stocks: 1,
          universe_def: { type: 'market', market: 'US' },
        },
      ],
    });
    let resolveLegacyUnsafe;
    let resolveLegacySafe;
    const legacyUnsafe = new Promise((resolve) => {
      resolveLegacyUnsafe = resolve;
    });
    const legacySafe = new Promise((resolve) => {
      resolveLegacySafe = resolve;
    });
    scanApi.queryScanResults.mockImplementation((scanId, request) => {
      const usesSurvivorFilter = request.required.conditions.some(
        (condition) => condition.field === 'correction_survivor',
      );
      if (scanId === 'scan-capable') {
        return Promise.resolve(usesSurvivorFilter
          ? {
              total: 0,
              unfiltered_total: 1,
              results: [],
              capabilities: { opportunity_state: true },
            }
          : {
              total: 1,
              unfiltered_total: 1,
              results: [{ symbol: 'CURRENT', company_name: 'Current Corp' }],
              capabilities: { opportunity_state: true },
            });
      }
      return usesSurvivorFilter ? legacyUnsafe : legacySafe;
    });

    renderWithProviders(<ScanPage />);

    expect(await screen.findByText(
      /Results:\s*1 stocks/i,
      {},
      { timeout: CAPABILITY_TRANSITION_TIMEOUT },
    )).toBeInTheDocument();
    await user.click(screen.getByText('Select Preset'));
    await user.click(await screen.findByRole(
      'option',
      { name: 'Correction Survivors' },
      { timeout: CAPABILITY_TRANSITION_TIMEOUT },
    ));
    expect(await screen.findByText(
      'No stocks match the applied logic',
      {},
      { timeout: CAPABILITY_TRANSITION_TIMEOUT },
    )).toBeInTheDocument();

    const capableRequests = scanApi.queryScanResults.mock.calls.filter(
      ([scanId]) => scanId === 'scan-capable',
    );
    expect(capableRequests).toHaveLength(2);
    expect(capableRequests[1][1]).toMatchObject({
      sort: { field: 'resilience_score', order: 'desc' },
      page: { number: 1, size: 50 },
    });

    await user.click(screen.getByRole('combobox', { name: 'Previous Scans' }));
    const scanOptions = await screen.findAllByRole('option');
    await user.click(scanOptions.at(-1));
    await waitFor(() => {
      expect(scanApi.queryScanResults.mock.calls.some(
        ([scanId, request]) => (
          scanId === 'scan-legacy'
          && request.required.conditions.some(
            (condition) => condition.field === 'correction_survivor',
          )
        ),
      )).toBe(true);
    }, { timeout: CAPABILITY_TRANSITION_TIMEOUT });

    await act(async () => {
      resolveLegacyUnsafe({
        total: 0,
        unfiltered_total: 1,
        results: [],
      });
    });

    await waitFor(() => {
      const legacyRequests = scanApi.queryScanResults.mock.calls.filter(
        ([scanId]) => scanId === 'scan-legacy',
      );
      expect(legacyRequests).toHaveLength(2);
      expect(legacyRequests[1][1]).toMatchObject({
        required: { conditions: [] },
        groups: [],
        sort: { field: 'composite_score', order: 'desc' },
        page: { number: 1, size: 50 },
      });
    }, { timeout: CAPABILITY_TRANSITION_TIMEOUT });
    expect(screen.queryByText('No stocks match the applied logic')).not.toBeInTheDocument();
    expect(screen.getByText('Loading results...')).toBeInTheDocument();

    await act(async () => {
      resolveLegacySafe({
        total: 1,
        unfiltered_total: 1,
        results: [{ symbol: 'LEGACY', company_name: 'Legacy Corp' }],
      });
    });

    expect(await screen.findByText(
      /Results:\s*1 stocks/i,
      {},
      { timeout: CAPABILITY_TRANSITION_TIMEOUT },
    )).toBeInTheDocument();
    expect(screen.getByText('Select Preset')).toBeInTheDocument();
    expect(scanApi.queryScanResults.mock.calls.filter(
      ([scanId]) => scanId === 'scan-legacy',
    )).toHaveLength(2);
  }, 40_000);

  it('keeps the applied rows and sort indicator atomic when a grouped query fails', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.features = { grouped_scan_filters: true };
    scanApi.getScanBootstrap.mockResolvedValue({
      is_stale: false,
      payload: {
        recent_scans: { scans: [] },
        selected_scan: { scan_id: 'scan-atomic', status: 'completed' },
        selected_scan_status: { status: 'completed' },
        filter_options: {
          ibd_industries: [],
          gics_sectors: [],
          ratings: [],
        },
      },
    });
    scanApi.queryScanResults.mockImplementation((_scanId, request) => {
      if (request.sort.field !== 'composite_score') {
        return Promise.reject(new Error('Sort request failed'));
      }
      return Promise.resolve({
        total: 1,
        unfiltered_total: 1,
        results: [{
          symbol: 'NVDA',
          company_name: 'NVIDIA',
          composite_score: 98,
          current_price: 900,
        }],
      });
    });

    renderWithProviders(<ScanPage />);

    await waitFor(() => {
      expect(scanApi.queryScanResults).toHaveBeenCalled();
    });
    expect(scanApi.queryScanResults.mock.calls[0][1].sort).toEqual({
      field: 'composite_score',
      order: 'desc',
    });
    expect(await screen.findByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
    expect(screen.getByText('Comp')).toHaveClass('Mui-active');

    fireEvent.click(screen.getByText('SE'));

    expect(await screen.findByText('Sort request failed')).toBeInTheDocument();
    expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
    expect(screen.getByText('Comp')).toHaveClass('Mui-active');
    expect(screen.getByText('SE')).not.toHaveClass('Mui-active');
    expect(scanApi.queryScanResults).toHaveBeenCalledWith(
      'scan-atomic',
      expect.objectContaining({
        sort: { field: 'se_setup_score', order: 'asc' },
      }),
      expect.any(Object),
    );
  });

  it('renders stale-tail warning returned by scan creation', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:us',
    };
    scanApi.createScan.mockResolvedValueOnce({
      scan_id: 'scan-warning',
      status: 'queued',
      total_stocks: 99,
      warnings: [STALE_TAIL_WARNING],
    });

    renderWithProviders(<ScanPage />);

    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));

    expect(await screen.findByText(STALE_TAIL_WARNING.message)).toBeInTheDocument();
  });

  it('renders the symbols-not-in-universe warning returned by scan creation', async () => {
    runtimeState.runtimeReady = true;
    window.history.replaceState(null, '', '/scan?symbols=NVDA%2CZZZZ');
    scanApi.createScan.mockResolvedValueOnce({
      scan_id: 'custom-warning',
      status: 'queued',
      total_stocks: 1,
      warnings: [{
        code: 'symbols_not_in_universe',
        message: 'Skipped 1 symbol not in the active stock universe: ZZZZ',
        dropped_symbols: ['ZZZZ'],
        dropped_count: 1,
      }],
    });

    renderWithProviders(<ScanPage />);

    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));

    expect(
      await screen.findByText('Skipped 1 symbol not in the active stock universe: ZZZZ')
    ).toBeInTheDocument();
  });

  it('renders any scan warning that carries a message', async () => {
    runtimeState.runtimeReady = true;
    window.history.replaceState(null, '', '/scan?symbols=NVDA');
    scanApi.createScan.mockResolvedValueOnce({
      scan_id: 'future-warning',
      status: 'queued',
      total_stocks: 1,
      warnings: [{ code: 'some_future_warning', message: 'A newer server says hello.' }],
    });

    renderWithProviders(<ScanPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));

    expect(await screen.findByText('A newer server says hello.')).toBeInTheDocument();
  });

  it('renders bootstrap stale-tail warning and clears it for a new scan', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    scanApi.getScanBootstrap.mockResolvedValue({
      is_stale: false,
      payload: {
        universe_stats: {
          active: 321,
          sp500: 500,
          by_exchange: { NYSE: 100, NASDAQ: 200, AMEX: 21 },
        },
        recent_scans: {
          scans: [
            {
              scan_id: 'scan-warning',
              status: 'completed',
              created_at: '2026-04-09T00:00:00Z',
              warnings: [STALE_TAIL_WARNING],
            },
          ],
        },
        selected_scan: {
          scan_id: 'scan-warning',
          status: 'completed',
          warnings: [STALE_TAIL_WARNING],
        },
        selected_scan_status: {
          status: 'completed',
          warnings: [STALE_TAIL_WARNING],
        },
        filter_options: {
          ibd_industries: [],
          gics_sectors: [],
          ratings: [],
        },
        results_page: {
          scan_id: 'scan-warning',
          total: 0,
          results: [],
        },
      },
    });

    renderWithProviders(<ScanPage />);

    expect(await screen.findByText(STALE_TAIL_WARNING.message)).toBeInTheDocument();

    await user.click(screen.getByRole('combobox', { name: 'Previous Scans' }));
    await user.click(await screen.findByRole('option', { name: 'New Scan' }));

    await waitFor(() => {
      expect(screen.queryByText(STALE_TAIL_WARNING.message)).not.toBeInTheDocument();
    });
  });

  it('auto-loads the latest completed scan after scan history refreshes from running-only state', async () => {
    runtimeState.runtimeReady = true;
    scanApi.getScans
      .mockResolvedValueOnce({
        scans: [
          {
            scan_id: 'scan-running',
            status: 'running',
            created_at: '2026-04-09T00:00:00Z',
          },
        ],
      })
      .mockResolvedValueOnce({
        scans: [
          {
            scan_id: 'scan-complete',
            status: 'completed',
            created_at: '2026-04-09T00:05:00Z',
          },
        ],
      });
    scanApi.getScanStatus.mockResolvedValue({ status: 'completed' });
    scanApi.queryScanResults.mockResolvedValue({
      total: 1,
      results: [
        {
          symbol: 'NVDA',
          company_name: 'NVIDIA',
          composite_score: 98,
          minervini_score: 92,
          current_price: 900,
          stage: 2,
        },
      ],
    });

    const { queryClient } = renderWithProviders(<ScanPage />);

    await waitFor(() => {
      expect(scanApi.getScans).toHaveBeenCalledTimes(1);
    });

    await act(async () => {
      await queryClient.invalidateQueries({ queryKey: ['scanHistory'] });
    });

    await waitFor(() => {
      expect(scanApi.getScans).toHaveBeenCalledTimes(2);
    });
    await waitFor(() => {
      expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-complete');
    });
    await waitFor(() => {
      expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
    });
  });

  it('auto-loads the market scan beneath a newer watchlist scan in history', async () => {
    runtimeState.runtimeReady = true;
    marketState.selectedMarket = 'US';
    scanApi.getScans.mockResolvedValue({
      scans: [
        { scan_id: 'watchlist-scan', status: 'completed', universe_def: { type: 'custom', symbols: ['AAPL'] } },
        { scan_id: 'us-scan', status: 'completed', universe_def: { type: 'market', market: 'US' } },
      ],
    });

    renderWithProviders(<ScanPage />);

    await waitFor(() => {
      expect(scanApi.getScanStatus).toHaveBeenCalledWith('us-scan');
    });
    expect(scanApi.getScanBootstrap.mock.calls.map(([scanId]) => scanId)).toEqual([null, 'us-scan']);
  });

  describe('history auto-load around watchlist scans', () => {
    const WATCHLIST_SCAN = { scan_id: 'watchlist-scan', status: 'completed', universe_def: { type: 'custom', symbols: ['AAPL'] } };
    const US_SCAN = { scan_id: 'us-scan', status: 'completed', universe_def: { type: 'market', market: 'US' } };
    const loadedScanIds = () => scanApi.getScanBootstrap.mock.calls.map(([scanId]) => scanId);
    const historyHolds = async (queryClient, scans) => {
      await waitFor(() => expect(queryClient.getQueryData(['scanHistory', 'US'])).toEqual({ scans }));
      await act(async () => {});
    };

    beforeEach(() => {
      runtimeState.runtimeReady = true;
      runtimeState.scanDefaults = { ...DEFAULT_SCAN_DEFAULTS, universe: 'market:us' };
      marketState.selectedMarket = 'US';
    });

    it('auto-loads a market scan that lands after only watchlist scans had finished', async () => {
      scanApi.getScans
        .mockResolvedValueOnce({ scans: [WATCHLIST_SCAN] })
        .mockResolvedValue({ scans: [US_SCAN, WATCHLIST_SCAN] });

      const { queryClient } = renderWithProviders(<ScanPage />);

      await historyHolds(queryClient, [WATCHLIST_SCAN]);
      expect(loadedScanIds()).toEqual([null]);

      await act(async () => {
        await queryClient.invalidateQueries({ queryKey: ['scanHistory'] });
      });

      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('us-scan'));
      expect(loadedScanIds()).toEqual([null, 'us-scan']);
    });

    it('follows the server market_view flag over the universe type', async () => {
      // A pre-migration custom row reconstructs as an "all" universe.
      const legacyCustom = { scan_id: 'legacy-custom', status: 'completed', universe_def: { type: 'all' }, market_view: false };
      scanApi.getScans.mockResolvedValue({ scans: [legacyCustom, { ...US_SCAN, market_view: true }] });

      renderWithProviders(<ScanPage />);

      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('us-scan'));
      expect(loadedScanIds()).toEqual([null, 'us-scan']);
    });

    it('auto-loads the market scan beneath 25 newer watchlist scans', async () => {
      const watchlistScans = Array.from({ length: 25 }, (_, index) => ({
        ...WATCHLIST_SCAN,
        scan_id: `watchlist-scan-${index}`,
      }));
      scanApi.getScans.mockResolvedValue({ scans: [...watchlistScans, US_SCAN] });

      renderWithProviders(<ScanPage />);

      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('us-scan'));
      expect(loadedScanIds()).toEqual([null, 'us-scan']);
    });

    it('keeps an opened watchlist scan when a market scan lands later', async () => {
      scanApi.getScans
        .mockResolvedValueOnce({ scans: [WATCHLIST_SCAN] })
        .mockResolvedValue({ scans: [US_SCAN, WATCHLIST_SCAN] });

      const { queryClient } = renderWithProviders(<ScanPage />);

      await historyHolds(queryClient, [WATCHLIST_SCAN]);
      fireEvent.mouseDown(await screen.findByLabelText('Previous Scans'));
      const option = await waitFor(() => {
        const element = document.querySelector('[role="option"][data-value="watchlist-scan"]');
        expect(element).not.toBeNull();
        return element;
      });
      fireEvent.click(option);
      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('watchlist-scan'));

      await act(async () => {
        await queryClient.invalidateQueries({ queryKey: ['scanHistory'] });
      });
      await waitFor(() => expect(scanApi.getScans).toHaveBeenCalledTimes(2));

      expect(loadedScanIds()).toEqual([null, 'watchlist-scan']);
      expect(scanApi.getScanStatus).not.toHaveBeenCalledWith('us-scan');
    });

    it('keeps a created scan when a market scan lands with it', async () => {
      const createdScan = { ...WATCHLIST_SCAN, scan_id: 'scan-new' };
      scanApi.getScans
        .mockResolvedValueOnce({ scans: [WATCHLIST_SCAN] })
        .mockResolvedValue({ scans: [createdScan, US_SCAN, WATCHLIST_SCAN] });
      scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-new', status: 'completed', total_stocks: 1 });

      const { queryClient } = renderWithProviders(<ScanPage />);

      await historyHolds(queryClient, [WATCHLIST_SCAN]);
      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
      await waitFor(() => expect(scanApi.getScans).toHaveBeenCalledTimes(2));

      expect(loadedScanIds()).toEqual([null]);
      expect(scanApi.getScanStatus).not.toHaveBeenCalledWith('us-scan');
    });

    describe('after a market switch', () => {
      let usScans;
      const switchMarket = async (rerender, market) => {
        marketState.selectedMarket = market;
        rerender(<ScanPage />);
        await waitFor(() => expect(scanApi.getScans).toHaveBeenCalledWith(expect.objectContaining({ market })));
        await act(async () => {});
      };
      const usScanLands = async (queryClient, scans) => {
        usScans = scans;
        await act(async () => {
          await queryClient.invalidateQueries({ queryKey: ['scanHistory'] });
        });
        await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('us-scan'));
      };

      beforeEach(() => {
        usScans = [WATCHLIST_SCAN];
        scanApi.getScans.mockImplementation(async ({ market } = {}) => (
          market === 'US' ? { scans: usScans } : { scans: [] }
        ));
      });

      it('auto-loads a US market scan after an opened scan and a round trip through HK', async () => {
        const { queryClient, rerender } = renderWithProviders(<ScanPage />);

        await historyHolds(queryClient, [WATCHLIST_SCAN]);
        fireEvent.mouseDown(await screen.findByLabelText('Previous Scans'));
        const option = await waitFor(() => {
          const element = document.querySelector('[role="option"][data-value="watchlist-scan"]');
          expect(element).not.toBeNull();
          return element;
        });
        fireEvent.click(option);
        await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('watchlist-scan'));

        await switchMarket(rerender, 'HK');
        await switchMarket(rerender, 'US');
        await usScanLands(queryClient, [US_SCAN, WATCHLIST_SCAN]);

        expect(loadedScanIds()).toEqual([null, 'watchlist-scan', 'us-scan']);
      });

      it('auto-loads a US market scan after a created scan and a round trip through HK', async () => {
        const createdScan = { ...WATCHLIST_SCAN, scan_id: 'scan-new' };
        scanApi.createScan.mockImplementationOnce(async () => {
          usScans = [createdScan, WATCHLIST_SCAN];
          return { scan_id: 'scan-new', status: 'completed', total_stocks: 1 };
        });

        const { queryClient, rerender } = renderWithProviders(<ScanPage />);

        await historyHolds(queryClient, [WATCHLIST_SCAN]);
        fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
        await historyHolds(queryClient, [createdScan, WATCHLIST_SCAN]);

        await switchMarket(rerender, 'HK');
        await switchMarket(rerender, 'US');
        await usScanLands(queryClient, [createdScan, US_SCAN, WATCHLIST_SCAN]);

        expect(loadedScanIds()).toEqual([null, 'us-scan']);
      });

      it('stops showing US results after switching to a market with no finished market scan', async () => {
        usScans = [US_SCAN];
        scanApi.queryScanResults.mockResolvedValue({
          total: 1,
          results: [{ symbol: 'NVDA', company_name: 'NVIDIA', composite_score: 98, current_price: 900, stage: 2 }],
        });

        const { rerender } = renderWithProviders(<ScanPage />);

        await waitFor(
          () => expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument(),
          { timeout: 3000 },
        );
        await switchMarket(rerender, 'JP');

        await waitFor(() => expect(screen.queryByText(/Results:\s*1 stocks/i)).not.toBeInTheDocument());
        expect(screen.queryByText('NVIDIA')).not.toBeInTheDocument();
      });
    });
  });

  it('disables scan creation with a hover warning when prices refresh is active for the selected market', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:us',
    };
    useRuntimeActivityMock.mockReturnValue({
      data: {
        bootstrap: {},
        summary: { active_market_count: 1, active_markets: ['US'], status: 'active' },
        markets: [
          {
            market: 'US',
            stage_key: 'prices',
            stage_label: 'Price Refresh',
            status: 'running',
            lifecycle: 'daily_refresh',
            progress_mode: 'determinate',
            percent: 30,
            current: 300,
            total: 1000,
            message: 'Refreshing prices',
          },
        ],
      },
    });

    renderWithProviders(<ScanPage />);

    const scanButton = await screen.findByRole('button', { name: 'Scan' });
    expect(scanButton).toBeDisabled();

    await user.hover(scanButton.parentElement);

    expect(
      await screen.findByText('US price refresh is running. Wait for it to finish before starting a scan.')
    ).toBeInTheDocument();
  });

  it('adds keyboard focus semantics to the disabled scan control wrapper when refresh is blocked', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:us',
    };
    useRuntimeActivityMock.mockReturnValue({
      data: {
        bootstrap: {},
        summary: { active_market_count: 1, active_markets: ['US'], status: 'active' },
        markets: [
          {
            market: 'US',
            stage_key: 'prices',
            stage_label: 'Price Refresh',
            status: 'running',
            lifecycle: 'daily_refresh',
            progress_mode: 'determinate',
            percent: 30,
            current: 300,
            total: 1000,
            message: 'Refreshing prices',
          },
        ],
      },
    });

    renderWithProviders(<ScanPage />);

    const scanButton = await screen.findByRole('button', { name: 'Scan' });
    expect(scanButton.parentElement).toHaveAttribute('tabindex', '0');
    expect(scanButton.parentElement).toHaveAttribute(
      'aria-label',
      'US price refresh is running. Wait for it to finish before starting a scan.'
    );
  });

  it('disables scan creation with a hover warning when fundamentals refresh is active for the selected market', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:us',
    };
    useRuntimeActivityMock.mockReturnValue({
      data: {
        bootstrap: {},
        summary: { active_market_count: 1, active_markets: ['US'], status: 'active' },
        markets: [
          {
            market: 'US',
            stage_key: 'fundamentals',
            stage_label: 'Fundamentals Refresh',
            status: 'queued',
            lifecycle: 'bootstrap',
            progress_mode: 'indeterminate',
            percent: null,
            current: null,
            total: null,
            message: 'Queued fundamentals refresh',
          },
        ],
      },
    });

    renderWithProviders(<ScanPage />);

    const scanButton = await screen.findByRole('button', { name: 'Scan' });
    expect(scanButton).toBeDisabled();

    await user.hover(scanButton.parentElement);

    expect(
      await screen.findByText('US fundamentals refresh is queued. Wait for it to finish before starting a scan.')
    ).toBeInTheDocument();
  });

  it('shows the backend market-refresh conflict message if a scan request loses the polling race', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:us',
    };
    scanApi.createScan.mockRejectedValueOnce({
      response: {
        status: 409,
        data: {
          detail: {
            code: 'market_refresh_active',
            message: 'US fundamentals refresh is running. Wait for it to finish before starting a scan.',
          },
        },
      },
      message: 'Request failed with status code 409',
    });

    renderWithProviders(<ScanPage />);

    const scanButton = await screen.findByRole('button', { name: 'Scan' });
    fireEvent.click(scanButton);

    expect(
      await screen.findByText('Error: US fundamentals refresh is running. Wait for it to finish before starting a scan.')
    ).toBeInTheDocument();
  });

  it('uses runtime capability listing-tier options when starting a scan', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:hk',
    };
    runtimeState.universeOptions = {
      markets: [
        {
          code: 'HK',
          label: 'Hong Kong',
          enabled: true,
          market: {
            value: 'market:HK',
            label: 'All Hong Kong',
            universe_def: { type: 'market', market: 'HK' },
          },
          mics: [
            {
              value: 'market:HK:mic:XHKG',
              label: 'XHKG',
              mic: 'XHKG',
              aliases: ['HKEX'],
              universe_def: { type: 'market', market: 'HK', mic: 'XHKG' },
            },
          ],
          indexes: [],
          listing_tiers: [
            {
              value: 'market:HK:mic:XHKG:tier:main_board',
              label: 'Main Board',
              key: 'main_board',
              mic: 'XHKG',
              aliases: [],
              universe_def: {
                type: 'market',
                market: 'HK',
                mic: 'XHKG',
                listing_tier: 'main_board',
              },
            },
          ],
        },
      ],
    };

    renderWithProviders(<ScanPage />);

    await user.click(await screen.findByRole('combobox', { name: 'Universe' }));
    await user.click(await screen.findByRole('option', { name: 'Main Board' }));
    await user.click(screen.getByRole('button', { name: 'Scan' }));

    await waitFor(() => {
      expect(scanApi.createScan).toHaveBeenCalled();
      expect(scanApi.createScan.mock.calls[0][0]).toEqual(
        expect.objectContaining({
          universe_def: {
            type: 'market',
            market: 'HK',
            mic: 'XHKG',
            listing_tier: 'main_board',
          },
        })
      );
    });
  });

  it('disables non-enabled markets from runtime capability options', async () => {
    const user = userEvent.setup();
    runtimeState.runtimeReady = true;
    runtimeState.universeOptions = {
      markets: [
        {
          code: 'US',
          label: 'United States',
          enabled: true,
          market: {
            value: 'market:US',
            label: 'All United States',
            universe_def: { type: 'market', market: 'US' },
          },
          mics: [],
          indexes: [],
          listing_tiers: [],
        },
        {
          code: 'HK',
          label: 'Hong Kong',
          enabled: false,
          market: {
            value: 'market:HK',
            label: 'All Hong Kong',
            universe_def: { type: 'market', market: 'HK' },
          },
          mics: [],
          indexes: [],
          listing_tiers: [],
        },
      ],
    };

    renderWithProviders(<ScanPage />);

    await user.click(await screen.findByRole('combobox', { name: 'Market' }));

    expect(await screen.findByRole('option', { name: 'United States' })).not.toHaveAttribute(
      'aria-disabled',
      'true'
    );
    expect(await screen.findByRole('option', { name: /Hong Kong/ })).toHaveAttribute(
      'aria-disabled',
      'true'
    );
  });

  it('lets the user refresh stale market data from a scan failure', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:hk',
    };
    scanApi.createScan.mockRejectedValueOnce({
      response: {
        status: 409,
        data: {
          detail: {
            code: 'market_data_stale',
            message: 'Price data is stale for HK.',
            stale_markets: [
              {
                market: 'HK',
                total_symbols: 10,
                covered_symbols: 9,
                uncovered_symbols: 1,
                oldest_last_cached_date: '2026-04-22',
                expected_date: '2026-04-24',
              },
            ],
          },
        },
      },
      message: 'Request failed with status code 409',
    });
    scanApi.refreshScanCache.mockResolvedValueOnce({
      status: 'queued',
      task_id: 'refresh-hk',
      message: 'Smart refresh started',
    });

    renderWithProviders(<ScanPage />);

    const scanButton = await screen.findByRole('button', { name: 'Scan' });
    fireEvent.click(scanButton);

    const refreshButton = await screen.findByRole('button', { name: /refresh hk data/i });
    fireEvent.click(refreshButton);

    await waitFor(() => {
      expect(scanApi.refreshScanCache).toHaveBeenCalledWith({ market: 'HK', mode: 'full' });
    });
  });

  it('renders structured refresh failure details without crashing', async () => {
    runtimeState.runtimeReady = true;
    runtimeState.scanDefaults = {
      ...DEFAULT_SCAN_DEFAULTS,
      universe: 'market:hk',
    };
    scanApi.createScan.mockRejectedValueOnce({
      response: {
        status: 409,
        data: {
          detail: {
            code: 'market_data_stale',
            message: 'Price data is stale for HK.',
            stale_markets: [{ market: 'HK' }],
          },
        },
      },
      message: 'Request failed with status code 409',
    });
    scanApi.refreshScanCache.mockRejectedValueOnce({
      response: {
        status: 400,
        data: {
          detail: {
            code: 'refresh_rejected',
            message: 'Refresh blocked for HK.',
          },
        },
      },
      message: 'Request failed with status code 400',
    });

    renderWithProviders(<ScanPage />);

    const scanButton = await screen.findByRole('button', { name: 'Scan' });
    fireEvent.click(scanButton);

    const refreshButton = await screen.findByRole('button', { name: /refresh hk data/i });
    fireEvent.click(refreshButton);

    expect(await screen.findByText('Error: Refresh blocked for HK.')).toBeInTheDocument();
  });

  describe('last-published data (#492)', () => {
    const US_PRICE_REFRESH = {
      data: {
        bootstrap: {},
        summary: { active_market_count: 1, active_markets: ['US'], status: 'active' },
        markets: [
          {
            market: 'US',
            stage_key: 'prices',
            stage_label: 'Price Refresh',
            status: 'running',
            lifecycle: 'daily_refresh',
            progress_mode: 'determinate',
            percent: 30,
            current: 300,
            total: 1000,
            message: 'Refreshing prices',
          },
        ],
      },
    };
    const OLD_SOURCE = {
      data_mode: 'last_published',
      as_of_date: '2026-10-01',
      expected_session: '2026-10-02',
      is_current: false,
      feature_run_id: 9,
    };
    const NVDA_PAGE = {
      total: 1,
      results: [{ symbol: 'NVDA', company_name: 'NVIDIA', composite_score: 98, current_price: 900, stage: 2 }],
    };

    beforeEach(() => {
      runtimeState.runtimeReady = true;
      runtimeState.scanDefaults = { ...DEFAULT_SCAN_DEFAULTS, universe: 'market:us' };
    });

    it('offers last-published data while a refresh blocks scanning and shows its age', async () => {
      useRuntimeActivityMock.mockReturnValue(US_PRICE_REFRESH);
      scanApi.createScan.mockResolvedValueOnce({
        scan_id: 'snap-1',
        status: 'completed',
        total_stocks: 1,
        published_source: OLD_SOURCE,
      });
      scanApi.getScanStatus.mockResolvedValue({ status: 'completed', published_source: OLD_SOURCE });
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);

      renderWithProviders(<ScanPage />);

      expect(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 })).toBeDisabled();
      fireEvent.click(await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 }));

      await waitFor(() => expect(scanApi.createScan).toHaveBeenCalledTimes(1));
      expect(scanApi.createScan.mock.calls[0][0]).toEqual(
        expect.objectContaining({ data_mode: 'last_published' }),
      );
      expect(
        await screen.findByText(
          'Last published data as of 2026-10-01. When this scan was created, the latest completed session was 2026-10-02.',
        ),
      ).toBeInTheDocument();
      await waitFor(
        () => expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument(),
        { timeout: 3000 },
      );
    });

    it('offers last-published data when the backend reports another active scan', async () => {
      scanApi.createScan.mockRejectedValueOnce({
        response: {
          status: 409,
          data: { detail: { code: 'scan_already_active', message: 'Another scan is already queued or running.' } },
        },
      });

      renderWithProviders(<ScanPage />);

      expect(screen.queryByText('Use last published data', { selector: 'button' })).not.toBeInTheDocument();
      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));

      expect(await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 })).toBeEnabled();
    });

    it('shows the source of a reloaded snapshot scan from history', async () => {
      scanApi.getScans.mockResolvedValue({
        scans: [{ scan_id: 'snap-old', status: 'completed', published_source: OLD_SOURCE }],
      });
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);

      renderWithProviders(<ScanPage />);

      expect(
        await screen.findByText(/^Last published data as of 2026-10-01/, {}, { timeout: 3000 }),
      ).toBeInTheDocument();
    });

    it('keeps the source notice with the snapshot scan after a later rejected request', async () => {
      window.history.replaceState(null, '', '/scan?symbols=NVDA');
      const activeConflict = {
        response: {
          status: 409,
          data: { detail: { code: 'scan_already_active', message: 'Another scan is already queued or running.' } },
        },
      };
      scanApi.createScan
        .mockRejectedValueOnce(activeConflict)
        .mockResolvedValueOnce({ scan_id: 'snap-social', status: 'completed', published_source: OLD_SOURCE })
        .mockRejectedValueOnce(activeConflict);
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);

      renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
      fireEvent.click(await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 }));
      expect(await screen.findByText(/^Last published data as of 2026-10-01/, {}, { timeout: 3000 })).toBeInTheDocument();

      fireEvent.click(screen.getByText('Scan', { selector: 'button' }));
      await waitFor(() => expect(scanApi.createScan).toHaveBeenCalledTimes(3));
      await screen.findByText('Error: Another scan is already queued or running.', {}, { timeout: 3000 });

      expect(screen.getByText(/^Last published data as of 2026-10-01/)).toBeInTheDocument();
    });

    it('stops offering last-published data once the backend says none qualifies', async () => {
      useRuntimeActivityMock.mockReturnValue(US_PRICE_REFRESH);
      scanApi.createScan.mockRejectedValueOnce({
        response: {
          status: 409,
          data: {
            detail: {
              code: 'snapshot_unavailable',
              reason: 'incomplete_coverage',
              message: 'The published snapshot is missing rows for some requested symbols.',
            },
          },
        },
      });

      renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 }));

      expect(
        await screen.findByText('Error: The published snapshot is missing rows for some requested symbols.', {}, { timeout: 3000 }),
      ).toBeInTheDocument();
      expect(screen.queryByText('Use last published data', { selector: 'button' })).not.toBeInTheDocument();
    });

    it('ignores a scan creation response after the user picked another scan', async () => {
      scanApi.getScans.mockResolvedValue({
        scans: [
          { scan_id: 'scan-a', status: 'completed' },
          { scan_id: 'scan-b', status: 'completed' },
        ],
      });
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);
      let resolveCreate;
      scanApi.createScan.mockReturnValueOnce(new Promise((resolve) => { resolveCreate = resolve; }));

      renderWithProviders(<ScanPage />);

      await waitFor(
        () => expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument(),
        { timeout: 3000 },
      );
      // Text and selector queries: role queries over the results table are
      // slow enough to time out under a loaded full-suite run.
      fireEvent.click(screen.getByText('Scan', { selector: 'button' }));
      fireEvent.mouseDown(screen.getByLabelText('Previous Scans'));
      const scanB = await waitFor(() => {
        const option = document.querySelector('[role="option"][data-value="scan-b"]');
        expect(option).not.toBeNull();
        return option;
      });
      fireEvent.click(scanB);
      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-b'));

      await act(async () => {
        resolveCreate({ scan_id: 'scan-late', status: 'queued', total_stocks: 10 });
      });

      expect(scanApi.getScanStatus).not.toHaveBeenCalledWith('scan-late');
      expect(screen.queryByText('Showing your previous results until the new scan finishes.')).not.toBeInTheDocument();

      // The late scan stays reachable instead of running unseen.
      expect(screen.getByText('A scan you started was created while you were viewing another scan.')).toBeInTheDocument();
      fireEvent.click(screen.getByText('Open scan', { selector: 'button' }));
      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-late'));
      expect(screen.queryByText('A scan you started was created while you were viewing another scan.')).not.toBeInTheDocument();
    });

    it('drops the retained results when the global market changes', async () => {
      marketState.selectedMarket = 'US';
      scanApi.getScans.mockImplementation(async ({ market } = {}) => (
        market === 'US' ? { scans: [{ scan_id: 'us-done', status: 'completed' }] } : { scans: [] }
      ));
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);
      scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-new', status: 'queued', total_stocks: 500 });
      scanApi.getScanStatus.mockImplementation(async (scanId) => (
        scanId === 'scan-new'
          ? { scan_id: 'scan-new', status: 'running', progress: 10, total_stocks: 500, completed_stocks: 50 }
          : { status: 'completed' }
      ));

      const { rerender } = renderWithProviders(<ScanPage />);

      await waitFor(
        () => expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument(),
        { timeout: 3000 },
      );
      fireEvent.click(screen.getByText('Scan', { selector: 'button' }));
      await screen.findByText('Showing your previous results until the new scan finishes.', {}, { timeout: 3000 });

      marketState.selectedMarket = 'HK';
      rerender(<ScanPage />);

      await waitFor(() => {
        expect(screen.queryByText('Showing your previous results until the new scan finishes.')).not.toBeInTheDocument();
      });
      expect(screen.queryByText(/Results:\s*1 stocks/i)).not.toBeInTheDocument();
    });

    it('tracks a scan started before history auto-loads the latest one', async () => {
      let resolveHistory;
      scanApi.getScans.mockReturnValueOnce(new Promise((resolve) => { resolveHistory = resolve; }));
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);
      let resolveCreate;
      scanApi.createScan.mockReturnValueOnce(new Promise((resolve) => { resolveCreate = resolve; }));
      scanApi.getScanStatus.mockImplementation(async (scanId) => (
        scanId === 'scan-new'
          ? { scan_id: 'scan-new', status: 'queued', progress: 0, total_stocks: 5, completed_stocks: 0 }
          : { status: 'completed' }
      ));

      renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
      await act(async () => {
        resolveHistory({ scans: [{ scan_id: 'scan-done', status: 'completed' }] });
      });
      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-done'));
      await act(async () => {
        resolveCreate({ scan_id: 'scan-new', status: 'queued', total_stocks: 5 });
      });

      await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-new'));
      expect(screen.queryByText(/was created while you were viewing another scan/)).not.toBeInTheDocument();
    });

    it('offers last-published data again once the rejected request changes', async () => {
      window.history.replaceState(null, '', '/scan?symbols=NVDA');
      useRuntimeActivityMock.mockReturnValue(US_PRICE_REFRESH);
      scanApi.createScan.mockRejectedValueOnce({
        response: {
          status: 409,
          data: { detail: { code: 'snapshot_unavailable', reason: 'incomplete_coverage', message: 'Missing rows.' } },
        },
      });

      renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 }));
      await screen.findByText('Error: Missing rows.', {}, { timeout: 3000 });
      expect(screen.queryByText('Use last published data', { selector: 'button' })).not.toBeInTheDocument();

      // Clearing the custom symbols makes it a market-wide request.
      fireEvent.click(screen.getByTestId('CancelIcon'));

      expect(await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 })).toBeEnabled();
    });

    it('scopes a stale-data rejection to the request that got it', async () => {
      window.history.replaceState(null, '', '/scan?symbols=NVDA');
      scanApi.createScan.mockRejectedValueOnce({
        response: {
          status: 409,
          data: { detail: { code: 'market_data_stale', message: 'NVDA prices are stale.' } },
        },
      });

      renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
      expect(
        await screen.findByText('Use last published data', { selector: 'button' }, { timeout: 3000 }),
      ).toBeEnabled();

      // A different universe was never found stale, so a normal scan is the answer.
      fireEvent.click(screen.getByTestId('CancelIcon'));

      await waitFor(() => {
        expect(screen.queryByText('Use last published data', { selector: 'button' })).not.toBeInTheDocument();
      });
    });

    it('does not select a scan created for the previous market', async () => {
      marketState.selectedMarket = 'US';
      let resolveCreate;
      scanApi.createScan.mockReturnValueOnce(new Promise((resolve) => { resolveCreate = resolve; }));

      const { rerender } = renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
      marketState.selectedMarket = 'HK';
      rerender(<ScanPage />);
      await act(async () => {
        resolveCreate({ scan_id: 'us-late', status: 'queued', total_stocks: 5 });
      });

      expect(scanApi.getScanStatus).not.toHaveBeenCalledWith('us-late');
      expect(screen.getByText('Open scan', { selector: 'button' })).toBeInTheDocument();
    });

    it('reloads the scan a market defaults to when the view was cleared while showing it', async () => {
      marketState.selectedMarket = 'US';
      const usLate = { scan_id: 'us-late', status: 'completed', universe_def: { type: 'market', market: 'US' } };
      scanApi.getScans.mockImplementation(async () => ({ scans: [] }));
      let resolveCreate;
      scanApi.createScan.mockReturnValueOnce(new Promise((resolve) => { resolveCreate = resolve; }));
      const loads = () => scanApi.getScanBootstrap.mock.calls.filter(([scanId]) => scanId === 'us-late').length;

      const { queryClient, rerender } = renderWithProviders(<ScanPage />);

      fireEvent.click(await screen.findByText('Scan', { selector: 'button' }, { timeout: 3000 }));
      marketState.selectedMarket = 'HK';
      rerender(<ScanPage />);
      await act(async () => {
        resolveCreate({ scan_id: 'us-late', status: 'completed', total_stocks: 5 });
      });
      fireEvent.click(screen.getByText('Open scan', { selector: 'button' }));
      await waitFor(() => expect(loads()).toBe(1));

      // US history already names the shown scan when the switch clears the view.
      scanApi.getScans.mockImplementation(async ({ market } = {}) => (
        market === 'US' ? { scans: [usLate] } : { scans: [] }
      ));
      queryClient.setQueryData(['scanHistory', 'US'], { scans: [usLate] });
      marketState.selectedMarket = 'US';
      rerender(<ScanPage />);

      await waitFor(() => expect(loads()).toBe(2));
    });

    it('keeps the previous completed results visible while a new scan runs', async () => {
      scanApi.getScans.mockResolvedValue({
        scans: [{ scan_id: 'scan-done', status: 'completed' }],
      });
      scanApi.queryScanResults.mockResolvedValue(NVDA_PAGE);
      scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-new', status: 'queued', total_stocks: 500 });
      scanApi.getScanStatus.mockImplementation(async (scanId) => (
        scanId === 'scan-new'
          ? { scan_id: 'scan-new', status: 'running', progress: 10, total_stocks: 500, completed_stocks: 50 }
          : { status: 'completed' }
      ));

      renderWithProviders(<ScanPage />);

      await waitFor(
        () => expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument(),
        { timeout: 3000 },
      );
      fireEvent.click(screen.getByText('Scan', { selector: 'button' }));

      expect(
        await screen.findByText('Showing your previous results until the new scan finishes.', {}, { timeout: 3000 }),
      ).toBeInTheDocument();
      expect(screen.getByText(/Results:\s*1 stocks/i)).toBeInTheDocument();
      expect(scanApi.queryScanResults).not.toHaveBeenCalledWith('scan-new', expect.anything(), expect.anything());
    });
  });
});

describe('ScanPage theme measurement', () => {
  const GEN = '30000000-0000-4000-8000-000000000001';
  const MEMORY = '20000000-0000-4000-8000-000000000001';
  const RUNTIME = {
    enabled: true,
    workspace_stage: 'control',
    schema_version: 1,
    environment: 'production',
    release: '147c2705',
    device_keys_allowed: false,
    experiment_salt: null,
  };
  const page = (...symbols) => ({
    total: symbols.length,
    results: symbols.map((symbol) => ({
      symbol, company_name: `${symbol} Inc`, composite_score: 90, current_price: 10, stage: 2,
    })),
  });
  const scanEvents = () => postThemeEvents.mock.calls.flatMap(([batch]) => batch)
    .filter((event) => event.event !== 'entry');
  const names = () => scanEvents().map((event) => event.event);
  const pause = () => act(async () => { await new Promise((resolve) => { setTimeout(resolve, 50); }); });

  beforeEach(async () => {
    sessionStorage.clear();
    runtimeState.runtimeReady = true;
    runtimeState.features = { themes: true };
    runtimeState.supportedMarkets = ['US', 'HK'];
    runtimeState.capabilities = { theme_measurement: RUNTIME };
    // The tab entered the economic overview and opened AI Memory.
    themeMeasurementClient({
      runtime: RUNTIME, supportedMarkets: ['US', 'HK'], themesEnabled: true, economicAuthority: true,
    });
    recordThemeEvent('entry', 'overview');
    await themeMeasurementClient().flush();
    selectTheme({
      economic_theme_id: MEMORY,
      constituents: ['MU', 'NVDA', '0700.HK'].map((canonical_symbol) => ({ canonical_symbol })),
    }, GEN);
    postThemeEvents.mockClear();
  });

  afterEach(() => {
    delete runtimeState.capabilities;
    delete runtimeState.supportedMarkets;
  });

  it('converts a member-only custom scan once, when its completed results are viewed', async () => {
    window.history.replaceState(null, '', '/scan?symbols=MU%2CNVDA');
    scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-member', status: 'queued' });
    scanApi.getScanStatus.mockResolvedValue({ status: 'completed' });
    scanApi.queryScanResults.mockResolvedValue(page('MU', 'NVDA'));

    renderWithProviders(<StrictMode><ScanPage /></StrictMode>);
    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));
    await screen.findByText(/Results:\s*2 stocks/i, {}, { timeout: 15000 });
    await pause();

    expect(names()).toEqual(['scan_submitted', 'scan_completed', 'results_viewed']);
    expect(scanEvents()[0]).toMatchObject({
      surface: 'scan', theme_id: MEMORY, generation_id: GEN, reason: 'member', eligible_count: 2,
    });
    expect(new Set(scanEvents().map((event) => event.correlation_id)).size).toBe(1);
  });

  it('marks a scan with any non-member as non-member', async () => {
    window.history.replaceState(null, '', '/scan?symbols=MU%2CAAPL');
    scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-mixed', status: 'queued' });

    renderWithProviders(<ScanPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(names()).toContain('scan_submitted'));
    expect(scanEvents()[0]).toMatchObject({ theme_id: MEMORY, reason: 'non_member' });
  });

  it('never counts an automatically loaded scan, and records explicit chart opens', async () => {
    scanApi.getScanBootstrap.mockResolvedValue({
      is_stale: false,
      payload: {
        selected_scan: { scan_id: 'scan-auto', status: 'completed' },
        selected_scan_status: { status: 'completed' },
        filter_options: { ibd_industries: [], gics_sectors: [], ratings: [] },
        results_page: { scan_id: 'scan-auto', ...page('MU', 'AAPL') },
      },
    });

    renderWithProviders(<ScanPage />);
    await screen.findByText(/Results:\s*2 stocks/i, {}, { timeout: 15000 });
    await pause();
    expect(postThemeEvents).not.toHaveBeenCalled();

    fireEvent.click(screen.getByText('MU'));
    fireEvent.click(screen.getByText('AAPL'));
    await waitFor(() => expect(scanEvents()).toHaveLength(2));
    expect(scanEvents().map(({ event, surface, theme_id, reason }) => [event, surface, theme_id, reason]))
      .toEqual([
        ['company_open', 'stock', MEMORY, 'member'],
        ['company_open', 'stock', MEMORY, 'non_member'],
      ]);
  });

  it('never completes an abandoned scan, even when it is reloaded from history', async () => {
    const user = userEvent.setup();
    window.history.replaceState(null, '', '/scan?symbols=MU');
    let status = 'running';
    scanApi.getScanStatus.mockImplementation(async () => ({ status }));
    scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-member', status: 'running' });
    scanApi.getScans.mockResolvedValue({
      scans: [{
        scan_id: 'scan-member', status: 'completed', created_at: '2026-04-09T00:00:00Z',
        universe_def: { type: 'custom', symbols: ['MU'] },
      }],
    });
    scanApi.queryScanResults.mockResolvedValue(page('MU'));

    renderWithProviders(<ScanPage />);
    await user.click(await screen.findByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-member'));
    await user.click(screen.getByRole('combobox', { name: 'Previous Scans' }));
    await user.click(await screen.findByRole('option', { name: 'New Scan' }));

    status = 'completed';
    await user.click(screen.getByRole('combobox', { name: 'Previous Scans' }));
    const [, scanOption] = await screen.findAllByRole('option');
    await user.click(scanOption);
    await screen.findByText(/Results:\s*1 stocks/i, {}, { timeout: 15000 });
    await pause();

    expect(names()).toEqual(['scan_submitted']);
  });

  it('sends the submission only after the create request settles', async () => {
    window.history.replaceState(null, '', '/scan?symbols=MU');
    let respond;
    scanApi.createScan.mockReturnValueOnce(new Promise((resolve) => { respond = resolve; }));
    // Never completes, so no later event can join the submission.
    scanApi.getScanStatus.mockResolvedValue({ status: 'queued' });

    renderWithProviders(<ScanPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(scanApi.createScan).toHaveBeenCalledTimes(1));
    await pause();
    expect(postThemeEvents).not.toHaveBeenCalled();

    await act(async () => { respond({ scan_id: 'scan-member', status: 'queued' }); });
    await waitFor(() => expect(names()).toEqual(['scan_submitted']));
    expect(scanEvents()[0]).toMatchObject({ theme_id: MEMORY, reason: 'member', eligible_count: 1 });
  });

  it('records a rejected submission against its correlation', async () => {
    window.history.replaceState(null, '', '/scan?symbols=MU');
    scanApi.createScan.mockRejectedValueOnce({
      response: { status: 409, data: { detail: { code: 'market_data_stale', message: 'Stale.' } } },
    });

    renderWithProviders(<ScanPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(names()).toEqual(['scan_submitted', 'action_failed']));
    const [submitted, failed] = scanEvents();
    expect(failed).toMatchObject({ surface: 'scan', reason: 'rejected', correlation_id: submitted.correlation_id });
  });

  it('keeps a queued scan measured when a second submission is rejected', async () => {
    const user = userEvent.setup();
    window.history.replaceState(null, '', '/scan?symbols=MU');
    let status = 'queued';
    scanApi.getScanStatus.mockImplementation(async () => ({ status }));
    scanApi.createScan
      .mockResolvedValueOnce({ scan_id: 'scan-member', status: 'queued' })
      .mockRejectedValueOnce({
        response: { status: 409, data: { detail: { code: 'scan_already_active', message: 'Busy.' } } },
      });
    scanApi.queryScanResults.mockResolvedValue(page('MU'));

    renderWithProviders(<ScanPage />);
    await user.click(await screen.findByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(scanApi.getScanStatus).toHaveBeenCalledWith('scan-member'));
    await user.click(screen.getByRole('button', { name: 'Scan' }));
    await waitFor(() => expect(names()).toEqual(['scan_submitted', 'scan_submitted', 'action_failed']));
    status = 'completed';
    await screen.findByText(/Results:\s*1 stocks/i, {}, { timeout: 15000 });

    await waitFor(() => expect(names()).toEqual([
      'scan_submitted', 'scan_submitted', 'action_failed', 'scan_completed', 'results_viewed',
    ]));
    const [first, , , completed] = scanEvents();
    expect(completed.correlation_id).toBe(first.correlation_id);
  });

  it('sends nothing when measurement is off', async () => {
    runtimeState.capabilities = { theme_measurement: { ...RUNTIME, enabled: false } };
    window.history.replaceState(null, '', '/scan?symbols=MU');
    scanApi.createScan.mockResolvedValueOnce({ scan_id: 'scan-member', status: 'completed' });
    scanApi.queryScanResults.mockResolvedValue(page('MU'));

    renderWithProviders(<ScanPage />);
    fireEvent.click(await screen.findByRole('button', { name: 'Scan' }));
    await screen.findByText(/Results:\s*1 stocks/i, {}, { timeout: 15000 });
    fireEvent.click(screen.getByText('MU'));
    expect(await screen.findByText('Chart MU')).toBeInTheDocument();
    await pause();
    expect(postThemeEvents).not.toHaveBeenCalled();
  });
});
