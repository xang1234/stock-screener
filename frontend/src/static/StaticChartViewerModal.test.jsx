import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { render, screen, waitFor } from '@testing-library/react';
import { ThemeProvider, createTheme } from '@mui/material/styles';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import StaticChartViewerModal from './StaticChartViewerModal';

const chartSpy = vi.fn();
const sidebarSpy = vi.fn();

vi.mock('../components/Charts/CandlestickChart', () => ({
  default: (props) => {
    chartSpy(props);
    return <div data-testid="static-candlestick-chart">{props.symbol}:{props.priceData?.length || 0}</div>;
  },
}));

vi.mock('../components/Scan/StockMetricsSidebar', () => ({
  default: (props) => {
    sidebarSpy(props);
    return (
      <div data-testid="static-stock-sidebar">
        {props.stockData?.symbol}:{props.fundamentals?.symbol}
        {props.children}
      </div>
    );
  },
}));

const renderModal = (props) => {
  const queryClient = new QueryClient({
    defaultOptions: {
      queries: {
        retry: false,
      },
    },
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <ThemeProvider theme={createTheme()}>
        <StaticChartViewerModal {...props} />
      </ThemeProvider>
    </QueryClientProvider>
  );
};

describe('StaticChartViewerModal', () => {
  beforeEach(() => {
    chartSpy.mockClear();
    sidebarSpy.mockClear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
  });

  it('renders exported bars and sidebar metadata without live API calls', async () => {
    globalThis.fetch = vi.fn(async (url) => {
      const path = String(url).split('/static-data/')[1];

      // Static data loads once the root manifest names its generation (flat here).
      if (path === 'manifest.json') {
        return { ok: true, status: 200, json: async () => ({ generated_at: '2026-04-03T20:10:00Z' }) };
      }

      if (path === 'charts/NVDA.json') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            generated_at: '2026-04-03T20:10:00Z',
            symbol: 'NVDA',
            bars: [
              { date: '2026-04-01', open: 100, high: 105, low: 99, close: 104, volume: 1000000 },
              { date: '2026-04-02', open: 104, high: 107, low: 103, close: 106, volume: 1200000 },
            ],
            stock_data: {
              symbol: 'NVDA',
              company_name: 'NVIDIA Corporation',
              ibd_group_rank: 1,
              ibd_industry_group: 'Semiconductors',
              gics_sector: 'Technology',
              gics_industry: 'Semiconductors',
              adr_percent: 3.7,
              eps_rating: 94,
            },
            fundamentals: {
              symbol: 'NVDA',
              description: 'AI chip leader',
              pe_ratio: 45.2,
            },
            sec_events: [
              {
                accession_number: '0001045810-26-000101',
                form: '8-K',
                filed_date: '2026-03-30',
                primary_event_type: 'material_agreement',
                primary_label: 'Material Agreement',
                item_codes: ['1.01'],
                filing_url: 'https://www.sec.gov/Archives/edgar/data/1045810/000104581026000101/a8k.htm',
              },
            ],
            short_interest: {
              summary: { source: 'finra', settlement_date: '2026-03-13', short_interest: 250000000, days_to_cover: 1.1 },
            },
          }),
        };
      }

      if (path === 'charts/MSFT.json') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            generated_at: '2026-04-03T20:10:00Z',
            symbol: 'MSFT',
            bars: [],
            stock_data: { symbol: 'MSFT', company_name: 'Microsoft Corporation' },
            fundamentals: { symbol: 'MSFT' },
          }),
        };
      }

      return {
        ok: false,
        status: 404,
        json: async () => ({}),
      };
    });

    renderModal({
      open: true,
      onClose: vi.fn(),
      initialSymbol: 'NVDA',
      chartIndex: {
        symbols: [
          { symbol: 'NVDA', rank: 1, path: 'charts/NVDA.json' },
          { symbol: 'MSFT', rank: 2, path: 'charts/MSFT.json' },
        ],
      },
    });

    expect(await screen.findByText('Stock 1 of 2', {}, { timeout: 10000 })).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByTestId('static-candlestick-chart')).toHaveTextContent('NVDA:2');
      expect(screen.getByTestId('static-stock-sidebar')).toHaveTextContent('NVDA:NVDA');
    });

    expect(chartSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        symbol: 'NVDA',
        priceData: expect.arrayContaining([
          expect.objectContaining({ date: '2026-04-01', close: 104 }),
        ]),
      })
    );
    expect(sidebarSpy).toHaveBeenCalledWith(
      expect.objectContaining({
        stockData: expect.objectContaining({ symbol: 'NVDA', company_name: 'NVIDIA Corporation' }),
        fundamentals: expect.objectContaining({ symbol: 'NVDA', pe_ratio: 45.2 }),
      })
    );
    expect(screen.getByText('Material Agreement')).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'View filing' })).toHaveAttribute('target', '_blank');
    expect(screen.getByText(/settled 2026-03-13/)).toBeInTheDocument();
    const requestedUrls = globalThis.fetch.mock.calls.map(([url]) => String(url));
    expect(requestedUrls.every((url) => url.includes('/static-data/') && !url.includes('/api'))).toBe(true);
  }, 10000);

  it('renders payloads without filings context unchanged', async () => {
    globalThis.fetch = vi.fn(async (url) => {
      const path = String(url).split('/static-data/')[1];
      if (path === 'manifest.json') {
        return { ok: true, status: 200, json: async () => ({ generated_at: '2026-04-03T20:10:00Z' }) };
      }
      if (path === 'charts/7203.T.json') {
        return {
          ok: true,
          status: 200,
          json: async () => ({
            generated_at: '2026-04-03T20:10:00Z',
            symbol: '7203.T',
            bars: [{ date: '2026-04-01', open: 1, high: 2, low: 1, close: 2, volume: 10 }],
            stock_data: { symbol: '7203.T' },
            fundamentals: { symbol: '7203.T' },
          }),
        };
      }
      return { ok: false, status: 404, json: async () => ({}) };
    });

    renderModal({
      open: true,
      onClose: vi.fn(),
      initialSymbol: '7203.T',
      chartIndex: { symbols: [{ symbol: '7203.T', rank: 1, path: 'charts/7203.T.json' }] },
    });

    await waitFor(() => {
      expect(screen.getByTestId('static-stock-sidebar')).toHaveTextContent('7203.T:7203.T');
    });
    expect(screen.queryByTestId('static-filings-section')).not.toBeInTheDocument();
  }, 10000);
});
