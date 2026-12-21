import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import StaticHomePage from './StaticHomePage';

const fetchStaticJson = vi.fn();
const useStaticManifest = vi.fn();
const useStaticChartIndex = vi.fn();
const useStaticMarket = vi.fn();
const modalSpy = vi.fn();
const priceSparklineSpy = vi.fn();
const correctionPanelSpy = vi.fn();
const staticCotSpy = vi.fn();

vi.mock('../dataClient', async (importOriginal) => ({
  ...(await importOriginal()),
  useStaticGeneration: () => ({ generation: 'flat', dataRoot: '' }),
  fetchStaticJson: (...args) => fetchStaticJson(...args),
  useStaticManifest: (...args) => useStaticManifest(...args),
  resolveStaticMarketEntry: (manifest, selectedMarket) => ({
    market: selectedMarket,
    display_name: manifest.markets[selectedMarket].display_name,
    pages: manifest.markets[selectedMarket].pages,
    assets: manifest.markets[selectedMarket].assets,
    features: manifest.markets[selectedMarket].features,
  }),
}));

vi.mock('../chartClient', () => ({
  useStaticChartIndex: (...args) => useStaticChartIndex(...args),
}));

vi.mock('../StaticMarketContext', () => ({
  useStaticMarket: (...args) => useStaticMarket(...args),
}));

vi.mock('../StaticChartViewerModal', () => ({
  default: (props) => {
    modalSpy(props);
    return <div data-testid="static-chart-modal" data-open={props.open ? 'yes' : 'no'} />;
  },
}));

vi.mock('../../components/Scan/PriceSparkline', () => ({
  default: (props) => {
    priceSparklineSpy(props);
    return <span data-testid="price-sparkline" />;
  },
}));

vi.mock('../../components/Scan/RSSparkline', () => ({
  default: () => <span data-testid="rs-sparkline" />,
}));

vi.mock('../../components/MarketScan/MarketHealthExposure', () => ({
  default: () => <div data-testid="market-health-exposure" />,
}));

vi.mock('../components/StaticCotSection', () => ({
  default: ({ manifest: rootManifest }) => {
    staticCotSpy(rootManifest);
    return rootManifest?.assets?.cot ? <div data-testid="static-cot-section" /> : null;
  },
}));

vi.mock('../../components/shared/CorrectionSurvivorsPanel', async () => {
  const actual = await vi.importActual('../../components/shared/CorrectionSurvivorsPanel');
  return {
    ...actual,
    default: (props) => {
      correctionPanelSpy(props);
      const ActualPanel = actual.default;
      return <ActualPanel {...props} />;
    },
  };
});

const manifest = {
  markets: {
    US: {
      display_name: 'United States',
      pages: {
        home: { path: 'markets/us/home.json' },
        scan: { path: 'markets/us/scan/manifest.json' },
      },
      assets: {
        charts: { path: 'markets/us/charts/index.json' },
      },
    },
  },
};

const makeLeadersPresetScreen = (minVolume = 100_000_000) => ({
  id: 'leaders_in_leading_groups',
  name: 'Leaders in Leading Groups',
  short_name: 'Leaders',
  description: 'Strong report-card stocks in top 40 IBD groups',
  tier: 2,
  filters: {
    minVolume,
    ibdGroupRank: { min: null, max: 40 },
    rsRating: { min: 80, max: null },
  },
  sort_by: 'composite_score',
  sort_order: 'desc',
});

const makeCorrectionSurvivorsPresetScreen = (overrides = {}) => ({
  id: 'correction_survivors',
  name: 'Correction Survivors',
  short_name: 'Survivors',
  description: 'Persisted correction survivors',
  tier: 1,
  filters: { correctionSurvivor: true },
  sort_by: 'resilience_score',
  sort_order: 'desc',
  ...overrides,
});

const makeLeaderRow = (index, overrides = {}) => ({
  symbol: `LEAD${String(index).padStart(2, '0')}`,
  company_name: `Leader ${index}`,
  composite_score: 100 - index,
  rs_rating: 95,
  current_price: 100 + index,
  rating: 'Strong Buy',
  volume: 150_000_000,
  market_cap: 2_000_000_000,
  currency: 'USD',
  ibd_industry_group: 'Semiconductors',
  ibd_group_rank: 10,
  price_sparkline_data: null,
  rs_sparkline_data: null,
  ...overrides,
});

describe('StaticHomePage', () => {
  let homePayload;
  let scanManifestPayload;
  let scanChunkPayload;

  beforeEach(() => {
    vi.clearAllMocks();
    modalSpy.mockClear();
    priceSparklineSpy.mockClear();
    correctionPanelSpy.mockClear();
    staticCotSpy.mockClear();
    delete manifest.assets;
    delete manifest.markets.US.features;
    delete manifest.markets.HK;
    useStaticManifest.mockReturnValue({
      data: manifest,
      isLoading: false,
      isError: false,
    });
    useStaticMarket.mockReturnValue({ selectedMarket: 'US' });
    useStaticChartIndex.mockReturnValue({
      data: {
        symbols: [
          { symbol: 'LOW', rank: 1, path: 'charts/LOW.json' },
          { symbol: 'NVDA', rank: 2, path: 'charts/NVDA.json' },
          { symbol: 'AAPL', rank: 3, path: 'charts/AAPL.json' },
        ],
      },
    });
    homePayload = {
      market_display_name: 'United States',
      freshness: {
        scan_as_of_date: '2026-04-24',
        breadth_latest_date: '2026-04-24',
        groups_latest_date: '2026-04-24',
      },
      key_markets: [],
      scan_summary: {
        top_results: [
          { symbol: 'SUMMARYONLY', company_name: 'Home Summary Only', composite_score: 99.9 },
        ],
      },
      top_groups: [],
    };
    scanManifestPayload = {
      rows_total: 3,
      default_filters: { minVolume: 100_000_000 },
      initial_rows: [
        {
          symbol: 'NVDA',
          company_name: 'NVIDIA Corporation',
          composite_score: 98.0,
          current_price: 100,
          rating: 'Strong Buy',
          volume: 180_000_000,
          market_cap: 2_000_000_000,
          currency: 'USD',
          price_sparkline_data: null,
          rs_sparkline_data: null,
        },
      ],
      chunks: [
        { path: 'markets/us/scan/chunks/chunk-0001.json' },
      ],
      preset_screens: [makeLeadersPresetScreen()],
    };
    scanChunkPayload = {
      rows: [
        {
          symbol: '0700.HK',
          company_name: 'Tencent Holdings',
          composite_score: 99.0,
          current_price: 25,
          rating: 'Buy',
          volume: 170_000_000,
          market_cap: 3_900_000_000_000,
          market_cap_usd: 500_000_000,
          currency: 'HKD',
          price_sparkline_data: null,
          rs_sparkline_data: null,
        },
        {
          symbol: 'AAPL',
          company_name: 'Apple Inc.',
          composite_score: 97.0,
          current_price: 200,
          rating: 'Buy',
          volume: 160_000_000,
          market_cap: 3_000_000_000,
          currency: 'USD',
          price_sparkline_data: null,
          rs_sparkline_data: null,
        },
      ],
    };

    fetchStaticJson.mockImplementation(async (path) => {
      if (path === 'markets/us/home.json') {
        return homePayload;
      }

      if (path === 'markets/us/scan/manifest.json') {
        return scanManifestPayload;
      }

      if (path === 'markets/us/scan/chunks/chunk-0001.json') {
        return scanChunkPayload;
      }

      throw new Error(`Unexpected static path: ${path}`);
    });
  });

  it('renders the snapshot while the scan bundle is still loading', async () => {
    const pendingChunk = new Promise(() => {});
    const defaultImpl = fetchStaticJson.getMockImplementation();
    fetchStaticJson.mockImplementation((path, ...rest) => (
      path === 'markets/us/scan/chunks/chunk-0001.json' ? pendingChunk : defaultImpl(path, ...rest)
    ));

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText(/Snapshot$/)).toBeInTheDocument();
    expect(screen.getByText('Loading top scan candidates')).toBeInTheDocument();
    expect(screen.queryByTestId('top-scan-candidates-section')).not.toBeInTheDocument();
    expect(screen.queryByText('Scan rankings unavailable')).not.toBeInTheDocument();
  });

  it('renders the baked earnings calendar and opens its charts in the static viewer', async () => {
    const dates = ['2026-04-27', '2026-04-28', '2026-04-29', '2026-04-30', '2026-05-01'];
    const days = ['MON', 'TUE', 'WED', 'THU', 'FRI'].map((weekday, i) => ({
      date: dates[i],
      weekday,
      count: weekday === 'TUE' ? 1 : 0,
      entries: weekday === 'TUE'
        ? [{ symbol: 'LOW', name: "Lowe's", market: 'US', earnings_date: '2026-04-28', currency: 'USD' }]
        : [],
    }));
    homePayload.earnings_calendar = {
      weeks: [{ week_start: '2026-04-27', week_end: '2026-05-01', total: 1, truncated: false, days }],
    };
    const user = userEvent.setup();

    renderWithProviders(<StaticHomePage />);

    const section = await screen.findByTestId('static-earnings-calendar-section');
    await user.click(within(section).getByRole('button', { name: 'LOW' }));
    await waitFor(() => {
      expect(modalSpy.mock.calls.at(-1)?.[0]).toMatchObject({ open: true, initialSymbol: 'LOW' });
    });
  });

  it('keeps the snapshot when the scan manifest fails to load', async () => {
    const defaultImpl = fetchStaticJson.getMockImplementation();
    fetchStaticJson.mockImplementation((path, ...rest) => (
      path === 'markets/us/scan/manifest.json'
        ? Promise.reject(new Error('scan manifest down'))
        : defaultImpl(path, ...rest)
    ));

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText(/Snapshot$/)).toBeInTheDocument();
    expect(await screen.findByText('Scan rankings unavailable')).toBeInTheDocument();
    expect(screen.queryByText('Failed to load the daily snapshot.')).not.toBeInTheDocument();
  });

  it('filters key market cards to entries with renderable close history', async () => {
    homePayload.key_markets = [
      {
        symbol: 'VALID',
        display_name: 'Valid Market',
        currency: 'USD',
        latest_close: 102,
        change_1d: 2,
        history: [{ close: 100 }, { close: null }, { close: 102 }],
      },
      {
        symbol: 'NULLS',
        display_name: 'Null History',
        currency: 'USD',
        latest_close: 10,
        change_1d: null,
        history: [{ close: null }],
      },
      {
        symbol: 'SINGLE',
        display_name: 'Single Close',
        currency: 'USD',
        latest_close: 20,
        change_1d: null,
        history: [{ close: 20 }],
      },
      {
        symbol: 'MISSING',
        display_name: 'Missing Price',
        currency: 'USD',
        latest_close: null,
        change_1d: null,
        history: [{ close: 19 }, { close: 20 }],
      },
    ];

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('VALID')).toBeInTheDocument();
    expect(screen.queryByText('NULLS')).not.toBeInTheDocument();
    expect(screen.queryByText('SINGLE')).not.toBeInTheDocument();
    expect(screen.queryByText('MISSING')).not.toBeInTheDocument();
    expect(priceSparklineSpy).toHaveBeenCalledWith(expect.objectContaining({
      data: [100, 102],
      showChange: false,
    }));
  });

  it('uses the shared snapshot freshness label', async () => {
    homePayload.freshness = {
      scan_as_of_date: '2026-06-12',
      snapshot_as_of_date: null,
      date_coherence_status: 'unanchored',
    };

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText(/Snapshot date unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/Scan 2026-06-12/)).toBeInTheDocument();
    expect(screen.getByText(/unanchored/)).toBeInTheDocument();
    expect(screen.queryByText(/As of 2026-06-12/)).not.toBeInTheDocument();
  });

  it('keeps top candidate price sparklines within the compact table width', async () => {
    scanChunkPayload.rows[0].price_sparkline_data = [20, 22, 24];
    scanChunkPayload.rows[0].price_trend = 1;
    scanChunkPayload.rows[0].price_change_1d = 12.3;

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('0700.HK')).toBeInTheDocument();
    expect(priceSparklineSpy).toHaveBeenCalledWith(expect.objectContaining({
      data: [20, 22, 24],
      width: 137,
      sparklineWidth: 86,
      change1d: 12.3,
    }));
  });

  it('loads top candidates from the static scan bundle, filters by market cap, and keeps chart navigation aligned', async () => {
    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('0700.HK')).toBeInTheDocument();
    expect(screen.getAllByText('MCap').length).toBeGreaterThan(0);
    expect(screen.getByText('$500.0M')).toBeInTheDocument();
    expect(screen.queryByText('HK$3.9T')).not.toBeInTheDocument();
    expect(fetchStaticJson).toHaveBeenCalledWith('markets/us/scan/manifest.json', '');
    expect(fetchStaticJson).toHaveBeenCalledWith('markets/us/scan/chunks/chunk-0001.json', '');
    expect(screen.queryByText('SUMMARYONLY')).not.toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('combobox', { name: 'Mkt Cap' }));
    await user.click(await screen.findByRole('option', { name: '>$1B' }));

    await waitFor(() => {
      expect(screen.queryByText('0700.HK')).not.toBeInTheDocument();
    });
    expect(screen.getByText('NVDA')).toBeInTheDocument();
    expect(screen.getByText('AAPL')).toBeInTheDocument();

    await user.click(screen.getByText('NVDA'));

    await waitFor(() => {
      const props = modalSpy.mock.calls.at(-1)?.[0];
      expect(props).toMatchObject({
        open: true,
        initialSymbol: 'NVDA',
        navigationSymbols: ['NVDA', 'AAPL'],
      });
    });
  });

  it('renders every dashboard section from home.json dashboard_sections without the scan bundle or chart index', async () => {
    manifest.markets.US.features = { opportunity_state: true };
    const rowsBySymbol = {
      '0700.HK': { ...scanChunkPayload.rows[0] },
      NVDA: { ...scanManifestPayload.initial_rows[0] },
      AAPL: { ...scanChunkPayload.rows[1] },
      LEAD01: makeLeaderRow(1),
      SURV1: {
        ...makeLeaderRow(5, { symbol: 'SURV1' }),
        correction_survivor: true,
        resilience_score: 90,
        action_state: 'setup_ready',
        opportunity_state: {},
      },
    };
    homePayload.dashboard_sections = {
      default_filters: { minVolume: 100_000_000 },
      top_candidates: {
        default: ['0700.HK', 'NVDA', 'AAPL'],
        by_market_cap_min: { 1000000000: ['NVDA', 'AAPL'] },
      },
      leaders: { min_volume: 100_000_000, symbols: ['LEAD01'] },
      correction_survivors: {
        complete: true,
        count: 7,
        counts_by_action_state: { setup_ready: 7 },
        symbols: ['SURV1'],
      },
      rows_by_symbol: rowsBySymbol,
      chart_entries: [
        { symbol: 'NVDA', rank: 2, path: 'markets/us/charts/NVDA.json' },
        { symbol: 'AAPL', rank: 3, path: 'markets/us/charts/AAPL.json' },
      ],
    };

    renderWithProviders(<StaticHomePage />);

    const topSection = await screen.findByTestId('top-scan-candidates-section');
    expect(within(topSection).getByText('0700.HK')).toBeInTheDocument();
    expect(within(topSection).getByText(/Dollar volume >= 100,000,000/)).toBeInTheDocument();
    const leadersSection = screen.getByTestId('leaders-in-leading-groups-section');
    expect(within(leadersSection).getByText('LEAD01')).toBeInTheDocument();
    expect(within(leadersSection).getByText(/dollar volume >= 100,000,000/)).toBeInTheDocument();
    const panel = screen.getByTestId('correction-survivors-panel');
    expect(within(panel).getByText('Total survivors: 7')).toBeInTheDocument();
    expect(within(panel).getByText('SURV1')).toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(screen.getByRole('combobox', { name: 'Mkt Cap' }));
    await user.click(await screen.findByRole('option', { name: '>$1B' }));
    await waitFor(() => {
      expect(within(topSection).queryByText('0700.HK')).not.toBeInTheDocument();
    });
    await user.click(within(topSection).getByText('NVDA'));

    await waitFor(() => {
      expect(modalSpy.mock.calls.at(-1)?.[0]).toMatchObject({
        open: true,
        initialSymbol: 'NVDA',
        navigationSymbols: ['NVDA', 'AAPL'],
        chartIndex: {
          symbols: homePayload.dashboard_sections.chart_entries,
          generation: 'flat',
        },
      });
    });
    const fetchedPaths = fetchStaticJson.mock.calls.map(([path]) => path);
    expect(fetchedPaths).toEqual(['markets/us/home.json']);
    expect(useStaticChartIndex).not.toHaveBeenCalledWith(expect.anything(), true);
  });

  it('does not start the scan bundle or chart index while home.json is in flight', async () => {
    fetchStaticJson.mockImplementation(() => new Promise(() => {}));

    renderWithProviders(<StaticHomePage />);

    await waitFor(() => expect(fetchStaticJson).toHaveBeenCalledWith('markets/us/home.json', ''));
    expect(fetchStaticJson.mock.calls.map(([path]) => path)).toEqual(['markets/us/home.json']);
    expect(useStaticChartIndex).not.toHaveBeenCalledWith(expect.anything(), true);
  });

  it('uses the static scan manifest default volume for Daily top candidates', async () => {
    scanManifestPayload.default_filters = { minVolume: 1_300_000 };
    scanManifestPayload.preset_screens = [makeLeadersPresetScreen(1_300_000)];
    scanManifestPayload.initial_rows = [
      {
        symbol: 'LOCALPASS',
        company_name: 'Local Liquid',
        composite_score: 88.0,
        current_price: 12,
        rating: 'Buy',
        volume: 5_000_000,
        market_cap: 2_000_000_000,
        currency: 'SGD',
        price_sparkline_data: null,
        rs_sparkline_data: null,
      },
      {
        symbol: 'TOOTHIN',
        company_name: 'Too Thin',
        composite_score: 99.0,
        current_price: 8,
        rating: 'Buy',
        volume: 900_000,
        market_cap: 2_000_000_000,
        currency: 'SGD',
        price_sparkline_data: null,
        rs_sparkline_data: null,
      },
    ];
    scanManifestPayload.chunks = [];
    scanManifestPayload.rows_total = scanManifestPayload.initial_rows.length;

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('LOCALPASS')).toBeInTheDocument();
    expect(screen.queryByText('TOOTHIN')).not.toBeInTheDocument();
  });

  it('uses market liquidity defaults and composite ranking for leaders in leading groups', async () => {
    scanManifestPayload.default_filters = { minVolume: 1_300_000 };
    scanManifestPayload.preset_screens = [makeLeadersPresetScreen(1_300_000)];
    scanManifestPayload.initial_rows = [
      makeLeaderRow(1, {
        symbol: 'LOCALLEAD',
        composite_score: 64.23,
        rs_rating: 94.94,
        volume: 2_000_000,
        ibd_group_rank: 26,
      }),
      makeLeaderRow(2, {
        symbol: 'THINLEAD',
        composite_score: 65.0,
        rs_rating: 99,
        volume: 900_000,
        ibd_group_rank: 10,
      }),
    ];
    scanManifestPayload.chunks = [];
    scanManifestPayload.rows_total = scanManifestPayload.initial_rows.length;

    renderWithProviders(<StaticHomePage />);

    const leadersSection = await screen.findByTestId('leaders-in-leading-groups-section');
    expect(
      within(leadersSection).getByText('Top 20 by report card: group rank <=40, RS >=80, dollar volume >= 1,300,000.')
    ).toBeInTheDocument();
    expect(within(leadersSection).getByText('LOCALLEAD')).toBeInTheDocument();
    expect(within(leadersSection).queryByText('THINLEAD')).not.toBeInTheDocument();
  });

  it('omits the leaders liquidity subtitle when the resolved preset has no volume floor', async () => {
    scanManifestPayload.default_filters = { minVolume: null };
    scanManifestPayload.preset_screens = [makeLeadersPresetScreen(null)];
    scanManifestPayload.initial_rows = [
      makeLeaderRow(1, {
        symbol: 'NOFLOOR',
        volume: 1,
        ibd_group_rank: 10,
        rs_rating: 90,
      }),
    ];
    scanManifestPayload.chunks = [];
    scanManifestPayload.rows_total = scanManifestPayload.initial_rows.length;

    renderWithProviders(<StaticHomePage />);

    const leadersSection = await screen.findByTestId('leaders-in-leading-groups-section');
    expect(
      within(leadersSection).getByText('Top 20 by report card: group rank <=40, RS >=80.')
    ).toBeInTheDocument();
    expect(within(leadersSection).queryByText(/dollar volume >=/i)).not.toBeInTheDocument();
    expect(within(leadersSection).getByText('NOFLOOR')).toBeInTheDocument();
  });

  it('shows top 20 leaders in leading groups after top scan candidates with leader-scoped chart navigation', async () => {
    const leaderRows = Array.from({ length: 21 }, (_, index) => makeLeaderRow(index + 1));
    // Verifies preset sorting stays exact and does not demote IPO-weighted rows behind lower-scoring full rows.
    leaderRows[1] = makeLeaderRow(2, { scan_mode: 'ipo_weighted' });
    const rejectedRows = [
      makeLeaderRow(31, { symbol: 'WEAKRS', rs_rating: 79 }),
      makeLeaderRow(32, { symbol: 'LATEGROUP', ibd_group_rank: 41 }),
      makeLeaderRow(33, { symbol: 'LOWSCORE', composite_score: 69 }),
      makeLeaderRow(34, { symbol: 'THINVOL', volume: 99_999_999 }),
    ];
    useStaticChartIndex.mockReturnValue({
      data: {
        symbols: [
          { symbol: 'LEAD01', rank: 1, path: 'charts/LEAD01.json' },
          { symbol: 'LEAD02', rank: 2, path: 'charts/LEAD02.json' },
        ],
      },
    });
    fetchStaticJson.mockImplementation(async (path) => {
      if (path === 'markets/us/home.json') {
        return {
          market_display_name: 'United States',
          freshness: {
            scan_as_of_date: '2026-04-24',
            breadth_latest_date: '2026-04-24',
            groups_latest_date: '2026-04-24',
          },
          key_markets: [],
          scan_summary: { top_results: [] },
          top_groups: [],
        };
      }

      if (path === 'markets/us/scan/manifest.json') {
        return {
          rows_total: leaderRows.length + rejectedRows.length,
          initial_rows: [],
          chunks: [
            { path: 'markets/us/scan/chunks/chunk-0001.json' },
          ],
          preset_screens: [makeLeadersPresetScreen()],
        };
      }

      if (path === 'markets/us/scan/chunks/chunk-0001.json') {
        return {
          rows: [...leaderRows, ...rejectedRows],
        };
      }

      throw new Error(`Unexpected static path: ${path}`);
    });

    renderWithProviders(<StaticHomePage />);

    const topCandidatesHeading = await screen.findByText('Top Scan Candidates');
    const leadersHeading = await screen.findByText('Leaders in Leading Groups');
    const topGroupsHeading = await screen.findByText('Top 10 Groups');
    expect(
      topCandidatesHeading.compareDocumentPosition(leadersHeading) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
    expect(
      leadersHeading.compareDocumentPosition(topGroupsHeading) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy();
    const leadersSection = screen.getByTestId('leaders-in-leading-groups-section');
    expect(within(leadersSection).getByText('LEAD01')).toBeInTheDocument();
    expect(within(leadersSection).getByText('LEAD02')).toBeInTheDocument();
    expect(within(leadersSection).queryByText('LEAD21')).not.toBeInTheDocument();
    expect(within(leadersSection).queryByText('WEAKRS')).not.toBeInTheDocument();
    expect(within(leadersSection).queryByText('LATEGROUP')).not.toBeInTheDocument();
    expect(within(leadersSection).queryByText('LOWSCORE')).not.toBeInTheDocument();
    expect(within(leadersSection).queryByText('THINVOL')).not.toBeInTheDocument();

    const user = userEvent.setup();
    await user.click(within(leadersSection).getByText('LEAD01'));

    await waitFor(() => {
      const props = modalSpy.mock.calls.at(-1)?.[0];
      expect(props).toMatchObject({
        open: true,
        initialSymbol: 'LEAD01',
        navigationSymbols: ['LEAD01', 'LEAD02'],
      });
    });
  });

  it('follows changed manifest preset membership and ordering for the static survivor panel', async () => {
    manifest.markets.US.features = { opportunity_state: true };
    homePayload.market_health_exposure = {
      date: '2026-08-21',
      stance: 'Confirmed Uptrend',
      benchmark_symbol: 'SPY',
    };
    scanManifestPayload.rows_total = 3;
    scanManifestPayload.initial_rows = [
      {
        ...makeLeaderRow(1),
        symbol: 'MANIFEST-SECOND',
        composite_score: 20,
        correction_survivor: false,
        resilience_score: 99,
        action_state: 'watch',
        opportunity_state: {},
      },
    ];
    scanManifestPayload.chunks = [{ path: 'markets/us/scan/chunks/chunk-0001.json' }];
    scanManifestPayload.preset_screens = [
      makeLeadersPresetScreen(),
      makeCorrectionSurvivorsPresetScreen({
        // Deliberately change both membership and sort semantics. The home
        // panel must follow this exported definition, not its ID or title.
        filters: { correctionSurvivor: false },
        sort_by: 'composite_score',
        sort_order: 'asc',
      }),
    ];
    scanChunkPayload.rows = [
      {
        ...makeLeaderRow(2),
        symbol: 'MANIFEST-FIRST',
        composite_score: 10,
        correction_survivor: false,
        resilience_score: 70,
        action_state: 'setup_ready',
        opportunity_state: {
          passed_checks: ['leadership_gate'],
          failed_checks: [],
          warnings: [],
          action_reasons: ['static persisted evidence'],
        },
      },
      {
        ...makeLeaderRow(3),
        symbol: 'HARDCODED-ONLY',
        composite_score: 1,
        correction_survivor: true,
        resilience_score: 100,
        action_state: 'exit_risk',
        opportunity_state: {},
      },
    ];

    renderWithProviders(<StaticHomePage />);

    const panel = await screen.findByTestId('correction-survivors-panel');
    expect(await within(panel).findByText('Total survivors: 2')).toBeInTheDocument();
    expect(within(panel).getByText('Setup Ready: 1')).toBeInTheDocument();
    expect(within(panel).getByText('Watch: 1')).toBeInTheDocument();
    expect(within(panel).getByText('Confirmed Uptrend')).toBeInTheDocument();
    expect(within(panel).getByText('2026-08-21 · SPY')).toBeInTheDocument();
    const survivorRows = within(panel).getAllByRole('row').slice(1);
    expect(survivorRows[0]).toHaveTextContent('MANIFEST-FIRST');
    expect(survivorRows[1]).toHaveTextContent('MANIFEST-SECOND');
    expect(within(panel).queryByText('HARDCODED-ONLY')).not.toBeInTheDocument();
    expect(correctionPanelSpy.mock.calls.at(-1)?.[0]).not.toHaveProperty('opportunityTelemetrySurface');

    const user = userEvent.setup();
    await user.click(within(panel).getByText('Setup Ready'));
    expect(await screen.findByText('static persisted evidence')).toBeInTheDocument();
  });

  it.each([
    ['missing', undefined],
    ['false', { opportunity_state: false }],
  ])('hides the static survivor panel when the market capability is %s', async (_label, features) => {
    if (features) manifest.markets.US.features = features;
    scanManifestPayload.preset_screens.push(makeCorrectionSurvivorsPresetScreen());

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('Top Scan Candidates')).toBeInTheDocument();
    expect(screen.queryByTestId('correction-survivors-panel')).not.toBeInTheDocument();
    expect(correctionPanelSpy).not.toHaveBeenCalled();
  });

  it('retains independent home sections but suppresses partial scan rankings after a chunk failure', async () => {
    manifest.markets.US.features = { opportunity_state: true };
    scanManifestPayload.rows_total = 4;
    scanManifestPayload.preset_screens.push(makeCorrectionSurvivorsPresetScreen());
    scanManifestPayload.chunks.push({ path: 'markets/us/scan/chunks/chunk-failed.json' });

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('Scan rankings unavailable')).toBeInTheDocument();
    expect(screen.getByTestId('market-health-exposure')).toBeInTheDocument();
    expect(screen.queryByText('Top Scan Candidates')).not.toBeInTheDocument();
    expect(screen.queryByText('Leaders in Leading Groups')).not.toBeInTheDocument();
    expect(screen.getByText('Survivor data incomplete')).toBeInTheDocument();
    expect(screen.queryByText('No correction survivors in this snapshot.')).not.toBeInTheDocument();
  });

  it('renders a complete static zero result distinctly from unavailable data', async () => {
    manifest.markets.US.features = { opportunity_state: true };
    scanManifestPayload.preset_screens.push(makeCorrectionSurvivorsPresetScreen());

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('No correction survivors in this snapshot.')).toBeInTheDocument();
    expect(screen.getByText('Total survivors: 0')).toBeInTheDocument();
    expect(screen.queryByText('Survivor data incomplete')).not.toBeInTheDocument();
  });

  it('marks the static survivor summary incomplete when capability exists without its preset', async () => {
    manifest.markets.US.features = { opportunity_state: true };

    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('Survivor data incomplete')).toBeInTheDocument();
    expect(screen.queryByText('No correction survivors in this snapshot.')).not.toBeInTheDocument();
  });

  it('does not request or render the live-only Social summary', async () => {
    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByText('Top Scan Candidates')).toBeInTheDocument();
    expect(screen.queryByText(/social signals/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/social pulse/i)).not.toBeInTheDocument();
    expect(
      fetchStaticJson.mock.calls.every(([path]) => !String(path).includes('social'))
    ).toBe(true);
  });

  it('places root-global COT after Market Health and before scan candidates', async () => {
    manifest.assets = { cot: { path: 'cot/index.json' } };
    renderWithProviders(<StaticHomePage />);

    const health = await screen.findByTestId('market-health-exposure');
    const cot = screen.getByTestId('static-cot-section');
    const candidates = await screen.findByTestId('top-scan-candidates-section');
    expect(health.compareDocumentPosition(cot) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(cot.compareDocumentPosition(candidates) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(staticCotSpy.mock.calls.at(-1)[0].assets.cot.path).toBe('cot/index.json');
  });

  it('hides COT positioning outside the US market', async () => {
    manifest.assets = { cot: { path: 'cot/index.json' } };
    manifest.markets.HK = { ...manifest.markets.US, display_name: 'Hong Kong' };
    useStaticMarket.mockReturnValue({ selectedMarket: 'HK' });
    renderWithProviders(<StaticHomePage />);

    expect(await screen.findByTestId('market-health-exposure')).toBeInTheDocument();
    expect(screen.queryByTestId('static-cot-section')).not.toBeInTheDocument();
  });
});
