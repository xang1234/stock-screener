import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router-dom';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import EconomicThemeDetailPage from './EconomicThemeDetailPage';
import EconomicThemeChips from '../research/EconomicThemeChips';
import apiClient from '../../../api/client';
import { postThemeEvents } from '../../../api/telemetry';
import { renderWithProviders } from '../../../test/renderWithProviders';

const economicApi = vi.hoisted(() => ({
  getEconomicThemeResearch: vi.fn(),
  getEconomicThemeResearchDetail: vi.fn(),
  getEconomicThemeCompanies: vi.fn(),
  getEconomicThemeMarketConfirmation: vi.fn(),
  getEconomicThemeMarketHistory: vi.fn(),
  getEconomicThemeHistory: vi.fn(),
}));
const runtimeState = vi.hoisted(() => ({}));
const marketState = vi.hoisted(() => ({}));

vi.mock('../../../api/economicThemes', () => economicApi);
vi.mock('../../../api/telemetry', () => ({ postThemeEvents: vi.fn() }));
vi.mock('../../../contexts/RuntimeContext', () => ({ useRuntime: () => runtimeState }));
vi.mock('../../../contexts/MarketContext', () => ({ useMarket: () => marketState }));
vi.mock('../../../api/client', () => ({ default: { get: vi.fn(), post: vi.fn() } }));
vi.mock('../../../components/MarketScan/WatchlistChartModal', () => ({
  default: ({ open, initialSymbol, symbols }) => (open ? <div>{`Chart ${initialSymbol} of ${symbols.length}`}</div> : null),
}));

const GEN_1 = '30000000-0000-4000-8000-000000000001';
const GEN_2 = '30000000-0000-4000-8000-000000000002';
const MEMORY = '20000000-0000-4000-8000-000000000001';
const SEMIS = '20000000-0000-4000-8000-000000000002';
const MERGED = '20000000-0000-4000-8000-000000000003';

const ranked = (percentile, rank) => ({
  eligible: true, reason: null, percentile, rank, tied_count: 1, rank_reason: null,
});

function memoryTheme(overrides = {}) {
  return {
    economic_theme_id: MEMORY,
    display_name: 'AI Memory',
    definition: 'Memory demand caused by AI infrastructure investment.',
    mechanism: 'Accelerator deployments increase high-bandwidth memory demand.',
    lifecycle: 'active',
    aliases: ['HBM'],
    facets: [{ dimension: 'technology', value: 'ai', display_value: 'AI' }],
    rankings: {
      broad_confirmation: ranked(88, 2),
      technical_attention: ranked(91, 1),
      fundamental_attention: {
        eligible: false, reason: 'no_selected_support', percentile: null, rank: null, tied_count: null, rank_reason: 'not_eligible',
      },
      narrative_attention: {
        eligible: null, reason: 'not_computed', percentile: null, rank: null, tied_count: null, rank_reason: 'eligibility_unknown',
      },
      emerging: {
        eligible: false, reason: 'lifecycle_not_emerging', percentile: null, rank: null, tied_count: null, rank_reason: 'not_eligible',
      },
    },
    evidence: {
      direct_observation_count: 4,
      derived_observation_count: 0,
      source_family_count: null,
      development_count: 2,
      signal_count: 2,
      latest_signal_at: '2026-12-01T10:00:00+00:00',
      development_support_counts: { present: 1, absent: 1 },
      source_family_count_by_channel: {
        technical: { count: null, window_days: null, reason: 'no_selected_support' },
        fundamental: { count: 2, window_days: 90, reason: null },
        narrative: { count: 0, window_days: 14, reason: null },
      },
    },
    exposure: { security_count: 2, markets: ['HK', 'US'], unresolved_exposure_count: 1 },
    exposures: [
      {
        security_id: 7,
        canonical_symbol: '0700.HK',
        market: 'HK',
        exposures: [
          { exposure_id: 'e1', exposure_kind: 'supplier', exposure_strength: 0, directness: 'direct' },
          { exposure_id: 'e2', exposure_kind: 'customer', exposure_strength: null, directness: null },
        ],
      },
      {
        security_id: 8,
        canonical_symbol: 'MU',
        market: 'US',
        exposures: [{ exposure_id: 'e3', exposure_kind: 'constituent', exposure_strength: 0.35 }],
      },
      {
        security_id: null,
        canonical_symbol: null,
        market: null,
        exposures: [{ exposure_id: 'e4', exposure_kind: 'constituent', exposure_strength: 0.9 }],
      },
    ],
    signals: [
      { signal_id: 's1', signal_kind: 'breakout', canonical_symbol: 'MU', available_at: '2026-12-01T10:00:00+00:00' },
      { signal_id: 's2', signal_kind: 'volume_surge', canonical_symbol: '0700.HK', available_at: null },
    ],
    developments: [
      {
        observation_id: 'd1',
        analysis_channel: 'narrative',
        development_support: 'present',
        classification: 'capacity_expansion',
        published_at: '2026-12-02T08:00:00+00:00',
        facts: { actor: 'SK Hynix', action: 'expands', object: 'HBM capacity', status: 'confirmed', summary: 'Hynix expands HBM capacity.', quantities: ['+20% wafers'] },
        citations: [{ source_id: 'src-1', quote: 'Capacity rises 20%.', url: 'https://example.com/hbm', url_reason: null }],
      },
      {
        observation_id: 'd2',
        analysis_channel: 'fundamental',
        development_support: 'absent',
        classification: null,
        published_at: null,
        facts: { actor: 'Vendor', action: 'denies', object: 'order', status: 'denied', summary: '<img src=x onerror=alert(1)>' },
        citations: [
          { source_id: 'src-2', quote: 'No order exists.', url: null, url_reason: 'url_unavailable' },
          { source_id: 'src-3', quote: 'Script link.', url: 'javascript:alert(1)', url_reason: null },
        ],
      },
    ],
    relationships: [
      {
        relationship_id: 'r1', kind: 'specialization', related_canonical_theme_id: SEMIS,
        related_display_name: 'Semiconductors', related_status: 'live',
      },
      {
        relationship_id: 'r2', kind: 'distinct', related_canonical_theme_id: null,
        related_display_name: null, related_status: 'unavailable',
      },
    ],
    ...overrides,
  };
}

function detailOf(generationId, theme, requested = theme.economic_theme_id) {
  return {
    generation_id: generationId,
    published_at: '2026-12-12T14:30:00+00:00',
    generation: { authority_mode: 'economic' },
    requested_economic_theme_id: requested,
    economic_theme_id: theme.economic_theme_id,
    ranking_cohorts: { broad_confirmation: { status: 'known', size: 12 } },
    theme,
  };
}

const scanOf = (market, fields = {}) => ({
  scan_id: `scan-${market}`,
  completed_at: '2026-12-11T09:00:00+00:00',
  as_of_date: '2026-12-11',
  universe_type: 'market',
  universe_market: market,
  screener_types: ['minervini'],
  composite_method: 'weighted_average',
  feature_run_id: 3,
  is_stale: false,
  missed_sessions: 0,
  stale_reason: null,
  ...fields,
});

const scanRow = (securityId, symbol, market, fields = {}) => ({
  security_id: securityId,
  canonical_symbol: symbol,
  market,
  exposures: [],
  status: 'matched',
  reason: null,
  passes: null,
  rating: null,
  composite_score: null,
  rs_rating: null,
  stage: null,
  stage_name: null,
  price: null,
  currency: null,
  setup: null,
  ...fields,
});

function companiesView(market, companies = [], scan = null) {
  const matched = companies.filter((row) => row.status === 'matched').length;
  return {
    companies_contract_version: 'economic-theme-companies-v1',
    generation_id: GEN_1,
    market,
    scan_status: scan ? 'available' : 'unavailable',
    scan_reason: scan ? null : 'no_completed_market_scan',
    scan,
    coverage: {
      total_theme_securities: 2,
      market_securities: companies.length,
      matched_in_scan: scan ? matched : null,
      missing_from_scan: scan ? companies.length - matched : null,
      symbol_unavailable_in_market: 0,
      unresolved_exposure_count: 1,
      excluded_other_market_count: 1,
      reason: null,
    },
    companies,
  };
}

const metric = (value, fields = {}) => ({ value, valid_count: 6, eligible_count: 8, reason: null, ...fields });

const horizon = (fields = {}) => ({
  start_date: '2026-12-04',
  end_date: '2026-12-11',
  eligible_count: 8,
  priced_count: 8,
  missing_count: 0,
  basket_return: 1.5,
  reason: null,
  benchmark_return: 0.5,
  benchmark_reason: null,
  relative_return: 1,
  top_contributor_share: 0.25,
  top_contributor_reason: null,
  ...fields,
});

function confirmationView(market, { scan = scanOf(market), breadth = {}, horizons = {}, ...fields } = {}) {
  return {
    market_confirmation_contract_version: 'economic-theme-market-confirmation-v1',
    methodology: 'current_constituents_snapshot',
    generation_id: GEN_1,
    published_at: '2026-12-12T14:30:00+00:00',
    requested_economic_theme_id: MEMORY,
    economic_theme_id: MEMORY,
    market,
    as_of_date: '2026-12-11',
    price_convention: 'adj_close',
    return_unit: 'percent',
    benchmark_symbol: market === 'HK' ? '2800.HK' : 'SPY',
    scan,
    scan_reason: scan ? null : 'no_completed_market_scan',
    coverage: {
      total_theme_securities: 10,
      market_securities: 8,
      matched_in_scan: 6,
      missing_from_scan: 2,
      symbol_unavailable_in_market: 0,
      unresolved_exposure_count: 0,
      excluded_other_market_count: 2,
      reason: null,
      coverage_ratio: 0.75,
    },
    breadth: {
      median_rs_rating: metric(80),
      stage_2_pct: metric(50),
      passes_template_pct: metric(50),
      above_sma50_pct: metric(50),
      above_sma200_pct: metric(50),
      within_10pct_of_52w_high_pct: metric(50),
      ...breadth,
    },
    horizons: { 5: horizon(), 21: horizon(), 63: horizon(), ...horizons },
    ...fields,
  };
}

const noBasketHistory = (market) => ({
  generation_id: GEN_1, market, series: [], latest: null, reason: 'basket_history_unavailable',
});

const semisTheme = () => memoryTheme({
  economic_theme_id: SEMIS, display_name: 'Semiconductors', exposures: [], relationships: [],
});
const catalog = (generationId) => ({ generation_id: generationId, generation: { authority_mode: 'economic' }, themes: [] });

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{`${location.pathname}${location.search}`}</output>;
}

function HistoryBack() {
  const navigate = useNavigate();
  return <button type="button" onClick={() => navigate(-1)}>History back</button>;
}

function renderAt(entry) {
  return renderWithProviders(
    <MemoryRouter initialEntries={[entry]}>
      <Routes>
        <Route path="/themes/:themeId" element={<EconomicThemeDetailPage />} />
        <Route path="/themes" element={<p>Economic Themes overview</p>} />
        <Route path="/scan" element={<p>Scan page</p>} />
        <Route path="/stocks/:ticker" element={<p>Stock page</p>} />
      </Routes>
      <LocationProbe />
      <HistoryBack />
    </MemoryRouter>,
  );
}

const location = () => screen.getByTestId('location').textContent;
const sent = () => postThemeEvents.mock.calls.flatMap(([batch]) => batch);
const opens = () => sent()
  .filter(({ event }) => event === 'entry' || event === 'theme_open')
  .map((event) => [event.event, event.surface, event.theme_id]);
const selection = () => JSON.parse(sessionStorage.getItem('themeMeasurement.selection.v1'));

describe('EconomicThemeDetailPage', () => {
  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    postThemeEvents.mockReset();
    postThemeEvents.mockResolvedValue({ status: 'stored' });
    Object.assign(runtimeState, {
      runtimeReady: true,
      features: { themes: true },
      supportedMarkets: ['US', 'HK'],
      capabilities: {
        theme_measurement: {
          enabled: true, workspace_stage: 'control', schema_version: 1, environment: 'production',
          release: 'test', device_keys_allowed: false, experiment_salt: null,
        },
      },
    });
    Object.assign(marketState, { selectableMarkets: ['US', 'HK'], selectedMarket: 'HK' });
    economicApi.getEconomicThemeResearch.mockReset();
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1));
    economicApi.getEconomicThemeMarketConfirmation.mockReset();
    economicApi.getEconomicThemeMarketConfirmation.mockImplementation(async (id, { market }) => confirmationView(market));
    economicApi.getEconomicThemeMarketHistory.mockReset();
    economicApi.getEconomicThemeMarketHistory.mockImplementation(async (id, { market }) => noBasketHistory(market));
    economicApi.getEconomicThemeCompanies.mockReset();
    economicApi.getEconomicThemeCompanies.mockImplementation(async (id, { market }) => companiesView(market));
    economicApi.getEconomicThemeResearchDetail.mockReset();
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      detailOf(generationId ?? GEN_1, id === SEMIS ? semisTheme() : memoryTheme())
    ));
    economicApi.getEconomicThemeHistory.mockReset();
    economicApi.getEconomicThemeHistory.mockResolvedValue({ generations: [], gaps: [] });
  });

  it('pins a direct link to the publication it loaded, headed by name with chips for ranked lenses only', async () => {
    renderAt(`/themes/${MEMORY}`);

    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory' })).toBeInTheDocument();
    await waitFor(() => expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_1}`));
    expect(economicApi.getEconomicThemeResearchDetail).toHaveBeenCalledTimes(1);
    expect(screen.getAllByRole('heading').map((heading) => heading.textContent).join(' ')).not.toContain(MEMORY);
    expect(screen.getByText(/Also known as HBM/)).toBeInTheDocument();
    expect(screen.getByText('Technology: AI')).toBeInTheDocument();
    expect(screen.getByText('Active theme · Published Dec 12, 2026, 14:30 UTC · ranks are global across markets'))
      .toBeInTheDocument();
    expect(within(screen.getByTestId('rank-chips')).getAllByText(/#/).map((chip) => chip.textContent))
      .toEqual(['Confirmed #2 of 12', 'Technicals #1']);
    expect(screen.getAllByRole('tab').map((tab) => tab.textContent))
      .toEqual(['Overview', 'Stocks 3', 'Developments 2', 'Evidence', 'Related 2']);
    expect(screen.getByRole('blockquote')).toHaveTextContent('Accelerator deployments increase high-bandwidth memory demand.');
    expect(screen.getByText('Memory demand caused by AI infrastructure investment.')).toBeInTheDocument();
    expect(screen.getByText(
      'Independent sources not published · 4 first-hand, 0 derived observations · 2 developments · '
      + '2 dated signals, latest Dec 1, 2026, 10:00 UTC',
    )).toBeInTheDocument();
    expect(screen.getByText('2 listed stocks:').parentElement).toHaveTextContent('0700.HK');
    expect(screen.getByRole('link', { name: 'Back to Economic Themes' })).toHaveAttribute('href', '/themes');
  });

  it('scores ranked lenses and never shows a rank or percentile for a lens that is not eligible', async () => {
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);
    const card = await screen.findByRole('region', { name: 'Signal scorecard' });

    expect(within(card).getByTestId('score-broad_confirmation')).toHaveTextContent('Confirmed88 pct#2 of 12');
    expect(within(card).getByTestId('score-technical_attention')).toHaveTextContent('Technicals91 pct#1');
    const unranked = [
      ['no_selected_support', 'Fundamentals: not ranked, no evidence in the scoring window'],
      ['not_computed', 'News flow: not ranked, not computed for this publication'],
      ['lifecycle_not_emerging', 'Emerging: not ranked, established themes are not scored'],
    ];
    for (const [reason, text] of unranked) {
      const line = within(card).getByTestId(`unranked-${reason}`);
      expect(line).toHaveTextContent(text);
      expect(line.textContent).not.toMatch(/#|pct/);
    }
    expect(within(screen.getByTestId('rank-chips')).queryByText(/Fundamentals|News flow|Emerging/)).toBeNull();
    for (const region of [card, screen.getByRole('banner')]) {
      expect(within(region).queryByText(/Limited evidence|Not applicable|Unavailable/)).toBeNull();
    }
    expect(await within(card).findByText('No rank history captured yet.')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledWith(MEMORY, { days: 30, asOf: '2026-12-12T14:30:00+00:00' });
  });

  it('groups lenses unranked for the same reason and names an early mention once', async () => {
    const notRanked = {
      eligible: false, reason: 'no_selected_support', percentile: null, rank: null, tied_count: null, rank_reason: 'not_eligible',
    };
    economicApi.getEconomicThemeResearchDetail.mockResolvedValue(detailOf(GEN_1, memoryTheme({
      definition: 'Economic exposure to AI Memory.',
      rankings: Object.fromEntries(
        ['broad_confirmation', 'technical_attention', 'fundamental_attention', 'narrative_attention', 'emerging']
          .map((key) => [key, notRanked]),
      ),
      evidence: { source_family_count: 3, direct_observation_count: 2, derived_observation_count: 1, development_count: 0, signal_count: null },
      exposure: { security_count: 0, markets: [] },
      exposures: [],
    })));
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);
    const card = await screen.findByRole('region', { name: 'Signal scorecard' });

    expect(within(card).getByTestId('unranked-no_selected_support')).toHaveTextContent(
      'Confirmed · News flow · Fundamentals · Technicals · Emerging: not ranked, no evidence in the scoring window',
    );
    expect(screen.getByText('Early mention · not ranked in any lens')).toBeInTheDocument();
    expect(screen.queryByText('Economic exposure to AI Memory.')).not.toBeInTheDocument();
    expect(screen.getByText(
      'Built from 3 independent sources: 2 first-hand, 1 derived · no developments yet · dated signals not published',
    )).toBeInTheDocument();
    expect(screen.getByText('No listed stocks linked yet.')).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Stocks 0' })).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).not.toHaveBeenCalled();
  });

  it('draws the lead lens across captured history and says how it moved', async () => {
    const generation = (at, ranking, observed = true) => ({
      generation_id: at,
      published_at: at,
      status: observed ? 'observed' : 'absent',
      ranking_cohorts: { broad_confirmation: { status: 'known', size: 12 } },
      observations: observed ? [{ economic_theme_id: MEMORY, rankings: { broad_confirmation: ranking } }] : [],
    });
    economicApi.getEconomicThemeHistory
      .mockResolvedValueOnce({
        canonical_economic_theme_id: MEMORY,
        generations: [
          generation('2026-12-08T01:00:00+00:00', ranked(70, 4)),
          generation('2026-12-09T01:00:00+00:00', null, false),
        ],
        gaps: [],
        has_more: true,
        next_cursor: 'page-2',
      })
      .mockResolvedValueOnce({
        canonical_economic_theme_id: MEMORY,
        generations: [generation('2026-12-10T01:00:00+00:00', ranked(88, 2))],
        gaps: [{ start: '2026-12-09T12:00:00+00:00', end: '2026-12-10T01:00:00+00:00', reason: 'generation_not_captured' }],
        has_more: false,
        next_cursor: null,
      });
    const { container } = renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);
    const card = await screen.findByRole('region', { name: 'Signal scorecard' });

    expect(await within(card).findByText(
      'Confirmed percentile · last 3 publications since Dec 8 · up 2 places · history has gaps',
    )).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledWith(
      MEMORY,
      { days: 30, asOf: '2026-12-12T14:30:00+00:00', cursor: 'page-2' },
    );
    expect(container.querySelectorAll('polyline')).toHaveLength(2);
  });

  it('groups companies by security, keeping HK zeros and telling unrated from weak', async () => {
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=companies`);

    const table = await screen.findByRole('table', { name: 'Companies exposed to this theme' });
    const hk = within(table).getByRole('link', { name: '0700.HK' });
    expect(hk).toHaveAttribute('href', '/stocks/0700.HK');
    const hkRow = hk.closest('tr');
    expect(within(hkRow).getByText('Supplier · strength 0.00 · Direct')).toBeInTheDocument();
    expect(within(hkRow).getByText('Customer · strength not rated')).toBeInTheDocument();
    expect(within(table).getByText('Symbol unavailable')).toBeInTheDocument();
    expect(screen.getByText(/2 stocks in HK, US\. 1 exposure could not be matched/)).toBeInTheDocument();
  });

  it('separates dated from undated records and shows published facts as text', async () => {
    const { container } = renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=developments`);

    expect(await screen.findByText('Hynix expands HBM capacity.')).toBeInTheDocument();
    expect(screen.getByText('Dec 2, 2026, 08:00 UTC')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Undated developments' })).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Undated signals' })).toBeInTheDocument();
    expect(screen.getByText('<img src=x onerror=alert(1)>')).toBeInTheDocument();
    expect(container.querySelector('img')).toBeNull();
    expect(screen.getByText('Status: denied')).toBeInTheDocument();
    expect(screen.getByText('No concrete development')).toBeInTheDocument();
    expect(screen.getByText('Concrete development reported')).toBeInTheDocument();
    expect(screen.getByText(/Volume surge · 0700\.HK/)).toBeInTheDocument();
  });

  it('links only http citations, in a new tab without an opener', async () => {
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=evidence`);

    const link = await screen.findByRole('link', { name: 'example.com' });
    expect(link).toHaveAttribute('href', 'https://example.com/hbm');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(screen.getAllByText('Source link unavailable')).toHaveLength(2);
    expect(screen.queryByRole('link', { name: /alert/ })).toBeNull();
    const channels = screen.getByRole('table', { name: 'Direct source families by channel' });
    expect(within(channels).getByText('No selected support')).toBeInTheDocument();
    expect(within(channels).getByText('2 in 90 days')).toBeInTheDocument();
    expect(within(channels).getByText('0 in 14 days')).toBeInTheDocument();
  });

  it('opens a related theme on the same publication and keeps the way back to Scan', async () => {
    renderWithProviders(
      <MemoryRouter initialEntries={[
        '/scan?symbols=0700.HK',
        { pathname: `/themes/${MEMORY}`, search: `?generation=${GEN_1}&section=relationships`, state: { from: '/scan?symbols=0700.HK', fromLabel: 'Scan' } },
      ]}
      >
        <Routes>
          <Route path="/themes/:themeId" element={<EconomicThemeDetailPage />} />
          <Route path="/scan" element={<p>Scan page</p>} />
        </Routes>
        <LocationProbe />
      </MemoryRouter>,
    );

    expect(await screen.findByText('Retired or unavailable theme')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('link', { name: 'Semiconductors' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Semiconductors' })).toBeInTheDocument();
    expect(location()).toBe(`/themes/${SEMIS}?generation=${GEN_1}`);
    expect(economicApi.getEconomicThemeResearchDetail).toHaveBeenLastCalledWith(SEMIS, { generationId: GEN_1 });

    fireEvent.click(screen.getByRole('link', { name: 'Back to Scan' }));
    expect(await screen.findByText('Scan page')).toBeInTheDocument();
    expect(location()).toBe('/scan?symbols=0700.HK');
  });

  it('offers a newer publication without leaving the pinned one on its own', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_2));
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      detailOf(generationId, memoryTheme({ definition: `Definition at ${generationId}.` }))
    ));
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);

    expect(await screen.findByText(/Newer publication available/)).toBeInTheDocument();
    expect(screen.getByText(`Definition at ${GEN_1}.`)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    expect(await screen.findByText(`Definition at ${GEN_2}.`)).toBeInTheDocument();
    expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_2}`);
    expect(screen.queryByText(/Newer publication available/)).not.toBeInTheDocument();
  });

  it('follows a merged link to its canonical theme and says so', async () => {
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      detailOf(generationId, semisTheme(), id)
    ));
    renderAt(`/themes/${MERGED}?generation=${GEN_1}&section=evidence`);

    expect(await screen.findByText(/merged into this one/)).toBeInTheDocument();
    await waitFor(() => expect(location()).toBe(`/themes/${SEMIS}?generation=${GEN_1}&section=evidence`));
    expect(screen.getByRole('heading', { level: 1, name: 'Semiconductors' })).toBeInTheDocument();
    expect(economicApi.getEconomicThemeResearchDetail).toHaveBeenCalledTimes(1);
  });

  it.each([
    ['generation_not_found', /no longer available/],
    ['economic_theme_not_found', /not in the publication this link was pinned to/],
  ])('offers the current publication when a pinned read is %s', async (code, message) => {
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => {
      if (generationId === GEN_2) throw Object.assign(new Error('gone'), { response: { status: 404, data: { detail: { code } } } });
      return detailOf(GEN_1, memoryTheme());
    });
    renderAt(`/themes/${MEMORY}?generation=${GEN_2}`);

    expect(await screen.findByText(message)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Retry' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Open current publication' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory' })).toBeInTheDocument();
    await waitFor(() => expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_1}`));
  });

  it('retries a failed load, then selects the theme and records research actions', async () => {
    economicApi.getEconomicThemeResearchDetail.mockRejectedValueOnce(new Error('Network Error'));
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=companies`);

    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));
    fireEvent.click(await screen.findByRole('link', { name: '0700.HK' }));
    expect(await screen.findByText('Stock page')).toBeInTheDocument();

    expect(selection()).toMatchObject({ themeId: MEMORY, generationId: GEN_1, members: ['0700.HK', 'MU'] });
    await waitFor(() => expect(sent().map((event) => [event.event, event.surface, event.reason])).toEqual([
      ['entry', 'detail', undefined],
      ['company_open', 'detail', 'member'],
    ]));
    expect(sent()[0]).toMatchObject({ theme_id: MEMORY, generation_id: GEN_1 });
  });

  it('records evidence and relationship opens against the pinned publication', async () => {
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=evidence`);

    fireEvent.click(await screen.findByRole('link', { name: 'example.com' }));
    fireEvent.click(screen.getByRole('tab', { name: 'Related 2' }));
    expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_1}&section=relationships`);
    fireEvent.click(screen.getByRole('link', { name: 'Semiconductors' }));

    await waitFor(() => expect(sent().map((event) => [event.event, event.theme_id, event.generation_id])).toEqual([
      ['entry', MEMORY, GEN_1],
      ['evidence_open', MEMORY, GEN_1],
      ['relationship_open', SEMIS, GEN_1],
      ['theme_open', SEMIS, GEN_1],
    ]));
    await waitFor(() => expect(selection()).toMatchObject({ themeId: SEMIS, generationId: GEN_1 }));
  });

  it('records opening a theme from a Scan chip in a live session', async () => {
    renderWithProviders(
      <MemoryRouter initialEntries={[
        '/scan',
        { pathname: `/themes/${MEMORY}`, search: `?generation=${GEN_1}`, state: { from: '/scan', fromLabel: 'Scan' } },
      ]}
      >
        <Routes>
          <Route path="/themes/:themeId" element={<EconomicThemeDetailPage />} />
          <Route
            path="/scan"
            element={(
              <EconomicThemeChips
                themes={[{ economic_theme_id: SEMIS, display_name: 'Semiconductors', exposure_kinds: ['constituent'] }]}
                generationId={GEN_1}
              />
            )}
          />
        </Routes>
      </MemoryRouter>,
    );
    await waitFor(() => expect(selection()).toMatchObject({ themeId: MEMORY }));

    fireEvent.click(screen.getByRole('link', { name: 'Back to Scan' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Semiconductors' }));

    expect(await screen.findByRole('heading', { level: 1, name: 'Semiconductors' })).toBeInTheDocument();
    await waitFor(() => expect(selection()).toMatchObject({ themeId: SEMIS, generationId: GEN_1 }));
    await waitFor(() => expect(opens()).toEqual([
      ['entry', 'detail', MEMORY],
      ['theme_open', 'detail', SEMIS],
    ]));
  });

  it('drops the selection while the next theme fails, and selects the theme again on the way back', async () => {
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => {
      if (id === SEMIS) throw Object.assign(new Error('down'), { response: { status: 503 } });
      return detailOf(generationId, memoryTheme());
    });
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=relationships`);
    await waitFor(() => expect(selection()).toMatchObject({ themeId: MEMORY }));

    fireEvent.click(screen.getByRole('link', { name: 'Semiconductors' }));
    expect(await screen.findByRole('button', { name: 'Retry' })).toBeInTheDocument();
    expect(selection()).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: 'History back' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory' })).toBeInTheDocument();
    await waitFor(() => expect(selection()).toMatchObject({
      themeId: MEMORY, generationId: GEN_1, members: ['0700.HK', 'MU'],
    }));
  });

  it('selects and records a theme that loads on retry after it failed', async () => {
    let semisDown = true;
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => {
      if (id === SEMIS && semisDown) {
        semisDown = false;
        throw new Error('Network Error');
      }
      return detailOf(generationId, id === SEMIS ? semisTheme() : memoryTheme());
    });
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}&section=relationships`);
    await waitFor(() => expect(selection()).toMatchObject({ themeId: MEMORY }));

    fireEvent.click(screen.getByRole('link', { name: 'Semiconductors' }));
    fireEvent.click(await screen.findByRole('button', { name: 'Retry' }));
    expect(selection()).toBeNull();

    expect(await screen.findByRole('heading', { level: 1, name: 'Semiconductors' })).toBeInTheDocument();
    await waitFor(() => expect(selection()).toMatchObject({ themeId: SEMIS, generationId: GEN_1, members: [] }));
    await waitFor(() => expect(opens()).toEqual([
      ['entry', 'detail', MEMORY],
      ['theme_open', 'detail', SEMIS],
    ]));
  });

  it('says a link was merged only on the theme it resolved to', async () => {
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      id === SEMIS ? detailOf(generationId, semisTheme()) : detailOf(generationId, memoryTheme(), id)
    ));
    renderAt(`/themes/${MERGED}?generation=${GEN_1}&section=relationships`);
    expect(await screen.findByText(/merged into this one/)).toBeInTheDocument();
    await waitFor(() => expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_1}&section=relationships`));

    fireEvent.click(screen.getByRole('link', { name: 'Semiconductors' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Semiconductors' })).toBeInTheDocument();
    expect(screen.queryByText(/merged into this one/)).not.toBeInTheDocument();
  });

  describe('price check on the overview', () => {
    const overviewPath = `/themes/${MEMORY}?generation=${GEN_1}`;
    const strip = () => screen.findByRole('region', { name: 'Price check' });
    const breadthOf = (section, key) => within(within(section).getByTestId(`breadth-${key}`));
    const chooseMarket = async (region, name) => {
      fireEvent.mouseDown(within(region).getByRole('combobox', { name: 'Market' }));
      fireEvent.click(await screen.findByRole('option', { name }));
    };
    const hkConfirmation = () => confirmationView('HK', {
      scan: scanOf('HK', { is_stale: true, missed_sessions: 2, stale_reason: 'stale_after_missed_session' }),
      breadth: {
        median_rs_rating: metric(82),
        stage_2_pct: metric(0),
        passes_template_pct: metric(null, { valid_count: 3, reason: 'insufficient_breadth_coverage' }),
        above_sma200_pct: metric(null, { valid_count: 0, reason: 'calendar_unavailable' }),
      },
      horizons: {
        5: horizon({
          priced_count: 7, missing_count: 1, basket_return: 3, benchmark_return: 1, relative_return: 2, top_contributor_share: 0.714,
        }),
        21: horizon({
          basket_return: 0,
          benchmark_return: null,
          benchmark_reason: 'benchmark_data_unavailable',
          relative_return: null,
          top_contributor_share: null,
          top_contributor_reason: 'zero_total_contribution',
        }),
        63: horizon({
          priced_count: 0,
          missing_count: 8,
          basket_return: null,
          reason: 'no_priced_members',
          relative_return: null,
          top_contributor_share: null,
          top_contributor_reason: 'no_priced_members',
        }),
      },
    });

    it('discloses the snapshot method and shows six breadth measures, keeping zeros and explaining gaps', async () => {
      economicApi.getEconomicThemeMarketConfirmation.mockResolvedValue(hkConfirmation());
      renderAt(overviewPath);
      const section = await strip();

      expect(await within(section).findByText(
        'Current-members snapshot: today’s 8 HK members replayed over past sessions, not the members the theme had on those dates.',
      )).toBeInTheDocument();
      expect(within(section).getByText('HK basket vs 2800.HK')).toBeInTheDocument();
      expect(within(section).getByText('As of 2026-12-11 · Benchmark 2800.HK · Adjusted closes · 6 of 8 in the scan (75.0%)'))
        .toBeInTheDocument();
      expect(within(section).getByText('Stale: 2 missed sessions')).toBeInTheDocument();
      expect(breadthOf(section, 'median_rs_rating').getByText('Median RS')).toBeInTheDocument();
      expect(breadthOf(section, 'median_rs_rating').getByText('82')).toBeInTheDocument();
      expect(breadthOf(section, 'median_rs_rating').getByText('6 of 8 with data')).toBeInTheDocument();
      expect(breadthOf(section, 'stage_2_pct').getByText('0.0%')).toBeInTheDocument();
      expect(breadthOf(section, 'passes_template_pct').getByText('Needs ≥5 stocks and ≥80% coverage')).toBeInTheDocument();
      expect(breadthOf(section, 'passes_template_pct').getByText('3 of 8 with data')).toBeInTheDocument();
      expect(breadthOf(section, 'above_sma50_pct').getByText('50.0%')).toBeInTheDocument();
      expect(breadthOf(section, 'above_sma200_pct').getByText('Market calendar unavailable')).toBeInTheDocument();
      expect(breadthOf(section, 'within_10pct_of_52w_high_pct').getByText('Within 10% of 52w high')).toBeInTheDocument();
      expect(economicApi.getEconomicThemeMarketConfirmation).toHaveBeenCalledWith(MEMORY, { market: 'HK', generationId: GEN_1 });
    });

    it('shows each horizon against the benchmark, keeping zero returns and explaining gaps', async () => {
      economicApi.getEconomicThemeMarketConfirmation.mockResolvedValue(hkConfirmation());
      renderAt(overviewPath);
      const section = await strip();
      const list = await within(section).findByRole('list', { name: 'Theme returns by horizon' });

      expect(within(list).getAllByRole('listitem').map((row) => row.textContent)).toEqual([
        '5d7 of 8 (1 missing)+2.0 pp+3.0% vs 2800.HK +1.0%',
        '21d8 of 8—0.0% vs 2800.HK Benchmark data unavailable',
        '63d0 of 8 (8 missing)—No priced members vs 2800.HK +0.5%',
      ]);
      expect(within(section).getByTestId('horizon-5')).toHaveAttribute('title', '2026-12-04 to 2026-12-11');
      expect(within(section).queryByText(/Price agrees|Price disagrees|Mixed/)).not.toBeInTheDocument();
      expect(within(section).queryByText(/Single-stock|One stock accounts for/)).not.toBeInTheDocument();
    });

    it('gives a rule-based verdict, warns about a one-stock basket and says a blocked breadth once', async () => {
      const blocked = metric(null, { valid_count: 1, eligible_count: 1, reason: 'insufficient_breadth_coverage' });
      economicApi.getEconomicThemeMarketConfirmation.mockResolvedValue(confirmationView('HK', {
        breadth: Object.fromEntries([
          'median_rs_rating', 'stage_2_pct', 'passes_template_pct', 'above_sma50_pct', 'above_sma200_pct',
          'within_10pct_of_52w_high_pct',
        ].map((key) => [key, blocked])),
        horizons: {
          5: horizon({ eligible_count: 1, priced_count: 1, relative_return: 0.4 }),
          21: horizon({ eligible_count: 1, priced_count: 1, basket_return: -9.9, benchmark_return: -7.2, relative_return: -2.7 }),
          63: horizon({ eligible_count: 1, priced_count: 1, relative_return: -33 }),
        },
      }));
      renderAt(overviewPath);
      const section = await strip();

      expect(await within(section).findByText('Price disagrees')).toBeInTheDocument();
      expect(within(section).getByText('Basket trails 2800.HK over both 21 and 63 sessions.')).toBeInTheDocument();
      expect(within(section).getByTestId('horizon-21')).toHaveTextContent('-2.7 pp-9.9% vs 2800.HK -7.2%');
      expect(within(section).getByText('Single-stock basket: these are 0700.HK’s own returns, not a theme-wide move.'))
        .toBeInTheDocument();
      expect(within(section).getByText(
        'Breadth needs at least 5 priced stocks with 80% coverage; this theme has 1 HK stock.',
      )).toBeInTheDocument();
      expect(within(section).queryByTestId('breadth-median_rs_rating')).not.toBeInTheDocument();
    });

    it('follows the market chosen here or on Companies, never showing the last market while the next loads', async () => {
      let serveUs;
      economicApi.getEconomicThemeMarketConfirmation.mockImplementation((id, { market }) => (market === 'HK'
        ? Promise.resolve(confirmationView('HK'))
        : new Promise((resolve) => { serveUs = () => resolve(confirmationView('US')); })));
      renderAt(overviewPath);
      let section = await strip();
      expect(await within(section).findByText(/Benchmark 2800\.HK/)).toBeInTheDocument();

      await chooseMarket(section, 'US · 1 company');

      expect(await within(section).findByText('Loading the price check for US')).toBeInTheDocument();
      expect(within(section).queryByText(/Benchmark 2800\.HK/)).not.toBeInTheDocument();
      serveUs();
      expect(await within(section).findByText(/Benchmark SPY/)).toBeInTheDocument();

      fireEvent.click(screen.getByRole('tab', { name: 'Stocks 3' }));
      await screen.findByRole('table', { name: 'Companies exposed to this theme' });
      const actions = screen.getByRole('region', { name: 'Screen and save companies' });
      expect(within(actions).getByText('1 symbol in US')).toBeInTheDocument();
      await chooseMarket(actions, 'HK · 1 company');
      fireEvent.click(screen.getByRole('tab', { name: 'Overview' }));

      section = await strip();
      expect(await within(section).findByText(/Benchmark 2800\.HK/)).toBeInTheDocument();
      expect(within(section).getByRole('combobox', { name: 'Market' })).toHaveTextContent('HK · 1 company');
    });

    it('keeps the overview when market confirmation fails, and retries it', async () => {
      economicApi.getEconomicThemeMarketConfirmation.mockRejectedValueOnce(new Error('Network Error'));
      renderAt(overviewPath);
      const section = await strip();

      expect(await within(section).findByText('Could not load the price check for HK.')).toBeInTheDocument();
      expect(screen.getByText('Accelerator deployments increase high-bandwidth memory demand.')).toBeInTheDocument();
      fireEvent.click(within(section).getByRole('button', { name: 'Retry' }));
      expect(await within(section).findByText(/^As of 2026-12-11/)).toBeInTheDocument();
      expect(within(section).queryByText(/Could not load/)).not.toBeInTheDocument();
    });

    it('reads nothing when no enabled market has companies in the theme', async () => {
      Object.assign(marketState, { selectableMarkets: ['JP'], selectedMarket: 'JP' });
      renderAt(overviewPath);
      const section = await strip();

      expect(within(section).getByText('No market enabled here has companies in this theme.')).toBeInTheDocument();
      expect(economicApi.getEconomicThemeMarketConfirmation).not.toHaveBeenCalled();
    });
  });

  it('waits for a fresh current publication instead of pinning a cached unpinned detail', async () => {
    const EXPIRED = '30000000-0000-4000-8000-000000000099';
    let unpinnedCalls = 0;
    let resolveFresh;
    economicApi.getEconomicThemeResearchDetail.mockImplementation((id, { generationId }) => {
      if (generationId === EXPIRED) {
        return Promise.reject(Object.assign(new Error('expired'), {
          response: { status: 404, data: { detail: { code: 'generation_not_found' } } },
        }));
      }
      if (!generationId) {
        unpinnedCalls += 1;
        if (unpinnedCalls === 1) return Promise.resolve(detailOf(GEN_1, memoryTheme()));
        return new Promise((resolve) => { resolveFresh = resolve; });
      }
      return Promise.resolve(detailOf(generationId, memoryTheme()));
    });

    const { rerender } = renderAt(`/themes/${MEMORY}`);
    await waitFor(() => expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_1}`));

    rerender(
      <MemoryRouter key="expired" initialEntries={[`/themes/${MEMORY}?generation=${EXPIRED}`]}>
        <LocationProbe />
        <Routes>
          <Route path="/themes/:themeId" element={<EconomicThemeDetailPage />} />
        </Routes>
      </MemoryRouter>,
    );
    fireEvent.click(await screen.findByRole('button', { name: 'Open current publication' }));
    await waitFor(() => expect(unpinnedCalls).toBe(2));
    expect(location()).toBe(`/themes/${MEMORY}`);

    await act(async () => { resolveFresh(detailOf(GEN_2, memoryTheme({ display_name: 'AI Memory v2' }))); });
    await waitFor(() => expect(location()).toBe(`/themes/${MEMORY}?generation=${GEN_2}`));
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory v2' })).toBeInTheDocument();
  });

  it('does not offer a backward refresh when the cached current catalog is older than the loaded detail', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue({
      generation_id: GEN_1,
      published_at: '2026-12-12T14:30:00+00:00',
      generation: { authority_mode: 'economic' },
      themes: [],
    });
    economicApi.getEconomicThemeResearchDetail.mockResolvedValue({
      ...detailOf(GEN_2, memoryTheme()),
      published_at: '2026-12-12T14:35:00+00:00',
    });

    renderAt(`/themes/${MEMORY}?generation=${GEN_2}`);
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory' })).toBeInTheDocument();
    await waitFor(() => expect(economicApi.getEconomicThemeResearch).toHaveBeenCalled());
    expect(screen.queryByText(/Newer publication available/)).not.toBeInTheDocument();
  });

  it('follows from the header in the selected market on this device and records it', async () => {
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);
    const header = within(await screen.findByRole('banner'));

    fireEvent.click(header.getByRole('button', { name: 'Follow in HK' }));

    expect(header.getByRole('button', { name: 'Following in HK' })).toBeInTheDocument();
    expect(header.getByText('Saved on this device')).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem('economicThemes.follows')).follows).toEqual([
      expect.objectContaining({ themeId: MEMORY, market: 'HK', lastSeenGenerationId: GEN_1 }),
    ]);
    await waitFor(() => expect(sent().filter(({ event }) => event === 'follow_changed')).toEqual([
      expect.objectContaining({
        surface: 'detail', theme_id: MEMORY, generation_id: GEN_1, market: 'HK', reason: 'followed',
      }),
    ]));
  });

  it('shows a follow of a theme since merged into this one as following it', async () => {
    localStorage.setItem('economicThemes.follows', JSON.stringify({
      version: 1,
      follows: [{ themeId: MERGED, market: 'HK', name: 'HBM Memory', lastSeenGenerationId: GEN_1 }],
    }));
    economicApi.getEconomicThemeResearch.mockResolvedValue({
      ...catalog(GEN_1),
      themes: [{ economic_theme_id: MEMORY, display_name: 'AI Memory' }],
      redirects: [{ source_theme_id: MERGED, target_theme_id: MEMORY, canonical_theme_id: MEMORY }],
    });

    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);

    expect(await screen.findByRole('button', { name: 'Following in HK' })).toBeInTheDocument();
  });

  it('uses the current canonical ID on a pinned pre-merge theme page and preserves the historical baseline ID', async () => {
    economicApi.getEconomicThemeResearchDetail.mockResolvedValue(
      detailOf(GEN_1, memoryTheme({ economic_theme_id: MERGED, display_name: 'HBM Memory' })),
    );
    economicApi.getEconomicThemeResearch.mockResolvedValue({
      ...catalog(GEN_2),
      themes: [{ economic_theme_id: MEMORY, display_name: 'AI Memory' }],
      redirects: [{ source_theme_id: MERGED, target_theme_id: MEMORY, canonical_theme_id: MEMORY }],
    });

    renderAt(`/themes/${MERGED}?generation=${GEN_1}`);
    const header = within(await screen.findByRole('banner'));

    fireEvent.click(header.getByRole('button', { name: 'Follow in HK' }));

    expect(header.getByRole('button', { name: 'Following in HK' })).toBeInTheDocument();
    expect(JSON.parse(localStorage.getItem('economicThemes.follows')).follows).toEqual([
      expect.objectContaining({
        themeId: MEMORY,
        name: 'AI Memory',
        market: 'HK',
        lastSeenGenerationId: GEN_1,
        lastSeenThemeId: MERGED,
        mergedFrom: [{ themeId: MERGED, name: 'HBM Memory' }],
      }),
    ]);
  });

  it('notes when follows are kept in memory only', async () => {
    localStorage.setItem('economicThemes.follows', JSON.stringify({ version: 99, follows: [] }));

    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);
    const header = within(await screen.findByRole('banner'));

    expect(header.getByText('This tab only · not saved')).toBeInTheDocument();
  });

  it('offers no following and does not reconcile saved follows on a preview publication', async () => {
    localStorage.setItem('economicThemes.follows', JSON.stringify({
      version: 1,
      follows: [{ themeId: MERGED, market: 'HK', name: 'HBM Memory', lastSeenGenerationId: GEN_1 }],
    }));
    economicApi.getEconomicThemeResearch.mockResolvedValue({
      ...catalog(GEN_1),
      generation: { authority_mode: 'legacy' },
      themes: [{ economic_theme_id: MEMORY, display_name: 'Preview AI Memory' }],
      redirects: [{ source_theme_id: MERGED, target_theme_id: MEMORY, canonical_theme_id: MEMORY }],
    });

    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);

    expect(await screen.findByText(/Economic Taxonomy preview/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^Follow/ })).toBeNull();
    expect(JSON.parse(localStorage.getItem('economicThemes.follows')).follows).toEqual([
      expect.objectContaining({ themeId: MERGED, name: 'HBM Memory' }),
    ]);
  });
});

describe('screening and saving a theme\'s companies', () => {
  const hkCompany = (code) => ({
    security_id: 1000 + code,
    canonical_symbol: `${String(code).padStart(4, '0')}.HK`,
    market: 'HK',
    exposures: [{ exposure_id: `x${code}`, exposure_kind: 'constituent', exposure_strength: null, directness: null }],
  });
  const hkCompanies = (count) => Array.from({ length: count }, (_, code) => hkCompany(code));
  const withCompanies = (exposures) => economicApi.getEconomicThemeResearchDetail
    .mockResolvedValue(detailOf(GEN_1, memoryTheme({ exposures })));
  const companiesPath = `/themes/${MEMORY}?generation=${GEN_1}&section=companies`;
  const openCompanies = async () => {
    renderAt(companiesPath);
    return screen.findByRole('region', { name: 'Screen and save companies' });
  };
  const usCompany = (id, symbol) => ({
    security_id: id,
    canonical_symbol: symbol,
    market: 'US',
    exposures: [{ exposure_id: `u${id}`, exposure_kind: 'constituent', exposure_strength: null, directness: null }],
  });
  const twoMarkets = () => [hkCompany(700), hkCompany(5), usCompany(1, 'MU'), usCompany(2, 'NVDA')];
  const pickMarket = async (actions, name) => {
    fireEvent.mouseDown(within(actions).getByRole('combobox', { name: 'Market' }));
    fireEvent.click(await screen.findByRole('option', { name }));
  };
  const stocksTab = () => screen.getByRole('tab', { name: /^Stocks/ });
  const revisitCompanies = async () => {
    fireEvent.click(screen.getByRole('tab', { name: 'Overview' }));
    await screen.findByRole('region', { name: 'Price check' });
    fireEvent.click(stocksTab());
    await screen.findByRole('table', { name: 'Companies exposed to this theme' });
    return screen.getByRole('region', { name: 'Screen and save companies' });
  };

  beforeEach(() => {
    localStorage.clear();
    sessionStorage.clear();
    vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    postThemeEvents.mockReset();
    postThemeEvents.mockResolvedValue({ status: 'stored' });
    apiClient.get.mockReset();
    apiClient.post.mockReset();
    Object.assign(runtimeState, {
      runtimeReady: true,
      features: { themes: true },
      supportedMarkets: ['US', 'HK'],
      capabilities: {
        theme_measurement: {
          enabled: true, workspace_stage: 'control', schema_version: 1, environment: 'production',
          release: 'test', device_keys_allowed: false, experiment_salt: null,
        },
      },
    });
    Object.assign(marketState, { selectableMarkets: ['US', 'HK'], selectedMarket: 'HK' });
    economicApi.getEconomicThemeResearch.mockReset();
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1));
    economicApi.getEconomicThemeMarketConfirmation.mockReset();
    economicApi.getEconomicThemeMarketConfirmation.mockImplementation(async (id, { market }) => confirmationView(market));
    economicApi.getEconomicThemeMarketHistory.mockReset();
    economicApi.getEconomicThemeMarketHistory.mockImplementation(async (id, { market }) => noBasketHistory(market));
    economicApi.getEconomicThemeCompanies.mockReset();
    economicApi.getEconomicThemeCompanies.mockImplementation(async (id, { market }) => companiesView(market));
    economicApi.getEconomicThemeResearchDetail.mockReset();
    economicApi.getEconomicThemeResearchDetail.mockResolvedValue(detailOf(GEN_1, memoryTheme()));
  });
  afterEach(() => vi.restoreAllMocks());

  it('hands the companies in one enabled market to Scan, says what it left out, and comes back', async () => {
    const actions = await openCompanies();

    expect(within(actions).getByText('1 symbol in HK')).toBeInTheDocument();
    expect(within(actions).getByText('Left out: 1 in another market · 1 without a valid symbol')).toBeInTheDocument();
    expect(within(actions).getByRole('button', { name: 'Direct exposures (1)' })).toBeEnabled();
    fireEvent.click(within(actions).getByRole('button', { name: 'Screen in Scan' }));

    expect(await screen.findByText('Scan page')).toBeInTheDocument();
    expect(location()).toBe('/scan?market=HK&symbols=0700.HK');
    fireEvent.click(screen.getByRole('button', { name: 'History back' }));
    expect(await screen.findByRole('table', { name: 'Companies exposed to this theme' })).toBeInTheDocument();
    expect(location()).toBe(companiesPath);
    expect(screen.getByRole('link', { name: 'Back to Economic Themes' })).toHaveAttribute('href', '/themes');
  });

  it('lists a market the runtime did not enable without letting it be picked', async () => {
    withCompanies([hkCompany(700), { ...hkCompany(1), canonical_symbol: '7203.T', market: 'JP' }]);
    const actions = await openCompanies();

    expect(within(actions).getByText('Left out: 1 in a market not enabled here')).toBeInTheDocument();
    fireEvent.mouseDown(within(actions).getByRole('combobox', { name: 'Market' }));
    expect(await screen.findByRole('option', { name: 'JP · 1 company · not enabled' }))
      .toHaveAttribute('aria-disabled', 'true');
  });

  it('offers no direct scope when no exposure was published as direct', async () => {
    withCompanies(hkCompanies(2));
    const actions = await openCompanies();

    expect(within(actions).getByRole('button', { name: 'Direct exposures (0)' })).toBeDisabled();
  });

  it('screens only the selected securities and keeps them selected on the way back', async () => {
    withCompanies([hkCompany(700), hkCompany(5), hkCompany(9988)]);
    const actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Selected securities (0)' }));
    expect(within(actions).getByText('Select the companies to use.')).toBeInTheDocument();
    expect(within(actions).getByRole('button', { name: 'Screen in Scan' })).toBeDisabled();
    expect(within(actions).getByRole('button', { name: 'Add to watchlist' })).toBeDisabled();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select 0700.HK' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select 9988.HK' }));
    fireEvent.click(within(actions).getByRole('button', { name: 'Screen in Scan' }));

    await waitFor(() => expect(location()).toBe('/scan?market=HK&symbols=0700.HK%2C9988.HK'));
    fireEvent.click(screen.getByRole('button', { name: 'History back' }));
    expect(await screen.findByRole('checkbox', { name: 'Select 0700.HK' })).toBeChecked();
    expect(screen.getByRole('checkbox', { name: 'Select 0005.HK' })).not.toBeChecked();
    expect(screen.getByRole('button', { name: 'Selected securities (2)' })).toHaveAttribute('aria-pressed', 'true');
  });

  it('keeps the scope, market and selected companies across a tab switch', async () => {
    withCompanies(twoMarkets());
    let actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Selected securities (0)' }));
    await pickMarket(actions, 'US · 2 companies');
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select MU' }));
    actions = await revisitCompanies();

    expect(within(actions).getByRole('button', { name: 'Selected securities (1)' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(actions).getByText('1 symbol in US')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'Select MU' })).toBeChecked();
    expect(screen.getByRole('checkbox', { name: 'Select NVDA' })).not.toBeChecked();
  });

  it('keeps choices changed after coming back from Scan across a tab switch', async () => {
    withCompanies(twoMarkets());
    let actions = await openCompanies();
    await pickMarket(actions, 'US · 2 companies');
    fireEvent.click(within(actions).getByRole('button', { name: 'Screen in Scan' }));
    await waitFor(() => expect(location()).toBe('/scan?market=US&symbols=MU%2CNVDA'));
    fireEvent.click(screen.getByRole('button', { name: 'History back' }));
    actions = await screen.findByRole('region', { name: 'Screen and save companies' });
    expect(within(actions).getByText('2 symbols in US')).toBeInTheDocument();

    fireEvent.click(within(actions).getByRole('button', { name: 'Selected securities (0)' }));
    await pickMarket(actions, 'HK · 2 companies');
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select 0700.HK' }));
    actions = await revisitCompanies();

    expect(within(actions).getByRole('button', { name: 'Selected securities (1)' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(actions).getByText('1 symbol in HK')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'Select 0700.HK' })).toBeChecked();
  });

  it('starts another theme with default choices', async () => {
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id) => detailOf(GEN_1, memoryTheme({
      economic_theme_id: id, display_name: id === SEMIS ? 'Semiconductors' : 'AI Memory', exposures: twoMarkets(),
    })));
    const actions = await openCompanies();
    fireEvent.click(within(actions).getByRole('button', { name: 'Selected securities (0)' }));
    await pickMarket(actions, 'US · 2 companies');
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select MU' }));

    fireEvent.click(screen.getByRole('tab', { name: /^Related/ }));
    fireEvent.click(await screen.findByRole('link', { name: 'Semiconductors' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Semiconductors' })).toBeInTheDocument();
    fireEvent.click(stocksTab());

    await screen.findByRole('table', { name: 'Companies exposed to this theme' });
    const semis = screen.getByRole('region', { name: 'Screen and save companies' });
    expect(within(semis).getByRole('button', { name: 'All companies (4)' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(semis).getByText('2 symbols in HK')).toBeInTheDocument();

    fireEvent.click(within(semis).getByRole('button', { name: 'Selected securities (0)' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select 0700.HK' }));
    fireEvent.click(screen.getByRole('button', { name: 'History back' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory' })).toBeInTheDocument();
    fireEvent.click(stocksTab());

    await screen.findByRole('table', { name: 'Companies exposed to this theme' });
    const restored = screen.getByRole('region', { name: 'Screen and save companies' });
    expect(within(restored).getByRole('button', { name: 'Selected securities (1)' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(restored).getByText('1 symbol in US')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: 'Select MU' })).toBeChecked();
  });

  it('previews the top stocks by RS on the overview with the same actions, and opens the full list', async () => {
    const companies = hkCompanies(8);
    withCompanies(companies);
    economicApi.getEconomicThemeCompanies.mockImplementation(async (id, { market }) => companiesView(
      market,
      companies.map((group, index) => scanRow(group.security_id, group.canonical_symbol, 'HK', { rs_rating: index * 10 })),
      scanOf('HK'),
    ));
    renderAt(`/themes/${MEMORY}?generation=${GEN_1}`);
    const preview = await screen.findByRole('region', { name: 'Stocks in this theme' });
    const table = within(preview).getByRole('table', { name: 'Top stocks in this theme' });

    await waitFor(() => expect(within(table).getAllByRole('link').map((link) => link.textContent)).toEqual([
      '0007.HK', '0006.HK', '0005.HK', '0004.HK', '0003.HK', '0002.HK',
    ]));
    expect(within(preview).getByText('Top 6 of 8 by RS · every stock: Constituent · strength not rated')).toBeInTheDocument();
    expect(within(table).queryByRole('columnheader', { name: 'Exposure' })).not.toBeInTheDocument();
    const actions = within(preview).getByRole('region', { name: 'Screen and save companies' });
    expect(within(actions).getByText('8 symbols in HK')).toBeInTheDocument();
    fireEvent.click(within(preview).getByRole('button', { name: 'View all 8 in Stocks' }));
    expect(await screen.findByRole('table', { name: 'Companies exposed to this theme' })).toBeInTheDocument();
    expect(location()).toBe(companiesPath);
  });

  it('keeps the exposure column with each stock\'s rationale when one is published', async () => {
    withCompanies([
      { ...hkCompany(700), exposures: [{ exposure_id: 'r1', exposure_kind: 'constituent', exposure_strength: null, rationale: 'Runs the cloud.' }] },
      hkCompany(5),
    ]);
    await openCompanies();
    const table = screen.getByRole('table', { name: 'Companies exposed to this theme' });

    expect(within(table).getByRole('columnheader', { name: 'Exposure' })).toBeInTheDocument();
    expect(within(table).getByText('Runs the cloud.')).toBeInTheDocument();
  });

  it('selects every company with a symbol at once, and clears them', async () => {
    const actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Selected securities (0)' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all companies' }));
    expect(within(actions).getByRole('button', { name: 'Selected securities (2)' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select all companies' }));
    expect(within(actions).getByRole('button', { name: 'Selected securities (0)' })).toBeInTheDocument();
  });

  it('blocks more than 2,000 symbols and points to the narrower scopes', async () => {
    withCompanies(hkCompanies(2001));
    const actions = await openCompanies();

    expect(within(actions).getByText(
      "2,001 symbols is more than Scan's limit of 2,000. Narrow the list with Direct exposures or Selected securities.",
    )).toBeInTheDocument();
    expect(within(actions).getByRole('button', { name: 'Screen in Scan' })).toBeDisabled();
    expect(within(actions).getByRole('button', { name: 'Add to watchlist' })).toBeDisabled();
  });

  it('hands a list too long for a link to Scan through this tab', async () => {
    withCompanies(hkCompanies(300));
    const actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Screen in Scan' }));

    await waitFor(() => expect(location()).toMatch(/^\/scan\?market=HK&symbols_ref=[\w-]+$/));
    expect(JSON.parse(sessionStorage.getItem('scan.symbolHandoff.v1')).symbols).toHaveLength(300);
  });

  it('keeps a long list here when this tab cannot store it', async () => {
    withCompanies(hkCompanies(300));
    const actions = await openCompanies();
    vi.spyOn(Storage.prototype, 'setItem').mockImplementation(() => {
      throw new DOMException('full', 'QuotaExceededError');
    });

    fireEvent.click(within(actions).getByRole('button', { name: 'Screen in Scan' }));

    expect(await within(actions).findByText(/too long for a link/)).toBeInTheDocument();
    expect(location()).toBe(companiesPath);
  });

  it('opens a company chart and records the company open', async () => {
    await openCompanies();

    fireEvent.click(screen.getByRole('button', { name: 'Open chart for 0700.HK' }));

    expect(await screen.findByText('Chart 0700.HK of 2')).toBeInTheDocument();
    await waitFor(() => expect(sent().map((event) => [event.event, event.surface, event.reason]))
      .toContainEqual(['company_open', 'detail', 'member']));
  });

  const watchlistServer = ({ saved = [] } = {}) => {
    apiClient.get.mockImplementation(async (url, config) => (url === '/v1/user-watchlists'
      ? { data: { watchlists: [{ id: 1, name: 'Leaders' }], total: 1 } }
      : {
        data: {
          memberships: Object.fromEntries(config.params.symbols.split(',')
            .map((symbol) => [symbol, saved.includes(symbol) ? [1] : []])),
        },
      }));
  };

  it('saves to a watchlist and says what it added, found already there, and skipped', async () => {
    withCompanies([hkCompany(700), hkCompany(5), hkCompany(9988)]);
    watchlistServer({ saved: ['9988.HK'] });
    apiClient.post.mockResolvedValue({ data: [{ id: 10, watchlist_id: 1, symbol: '0700.HK' }] });
    const actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Add to watchlist' }));
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Leaders' }));

    expect(await within(actions).findByText(
      'Saved 1 of 3. 1 already in the watchlist. Skipped 1 not in the active stock universe: 0005.HK.',
    )).toBeInTheDocument();
    expect(apiClient.post).toHaveBeenCalledWith(
      '/v1/user-watchlists/1/items/bulk', { symbols: ['0700.HK', '0005.HK', '9988.HK'] },
    );
    await waitFor(() => expect(sent()).toContainEqual(expect.objectContaining({
      event: 'watchlist_added', reason: 'member', eligible_count: 1,
    })));
  });

  it('drops a save summary once the companies to save change', async () => {
    withCompanies([hkCompany(700), hkCompany(5), hkCompany(9988)]);
    watchlistServer({ saved: ['9988.HK'] });
    apiClient.post.mockResolvedValue({ data: [{ id: 10, watchlist_id: 1, symbol: '0700.HK' }] });
    const actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Add to watchlist' }));
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Leaders' }));
    expect(await within(actions).findByText(/^Saved 1 of 3\./)).toBeInTheDocument();
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' });
    await waitFor(() => expect(screen.queryByRole('menu')).not.toBeInTheDocument());
    expect(within(actions).getByText(/^Saved 1 of 3\./)).toBeInTheDocument();
    fireEvent.click(within(actions).getByRole('button', { name: 'Selected securities (0)' }));
    fireEvent.click(screen.getByRole('checkbox', { name: 'Select 0700.HK' }));

    expect(within(actions).getByText('1 symbol in HK')).toBeInTheDocument();
    expect(within(actions).queryByText(/^Saved/)).not.toBeInTheDocument();
  });

  it('shows a failed save instead of a result', async () => {
    withCompanies([hkCompany(700), hkCompany(5)]);
    watchlistServer();
    apiClient.post.mockRejectedValue(Object.assign(new Error('Request failed'), {
      response: { status: 500, data: { detail: 'Watchlist store unavailable' } },
    }));
    const actions = await openCompanies();

    fireEvent.click(within(actions).getByRole('button', { name: 'Add to watchlist' }));
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Leaders' }));

    expect(await screen.findByText('Watchlist store unavailable')).toBeInTheDocument();
    expect(within(actions).queryByText(/^Saved/)).not.toBeInTheDocument();
  });

  describe('joined to the latest market scan', () => {
    const companiesTable = () => screen.findByRole('table', { name: 'Companies exposed to this theme' });
    const rowOf = (table, symbol) => within(table).getByRole('link', { name: symbol }).closest('tr');
    const serveCompanies = (views) => economicApi.getEconomicThemeCompanies
      .mockImplementation(async (id, { market }) => views[market] ?? companiesView(market));

    it('shows RS, stage, setup and Pass or Fail for the market\'s companies, keeping zeros', async () => {
      serveCompanies({
        HK: companiesView('HK', [scanRow(7, '0700.HK', 'HK', {
          passes: false, rs_rating: 0, stage: 2, stage_name: 'Stage 2', setup: { pattern: 'VCP', score: 0, ready: false, pivot_price: null },
        })], scanOf('HK', { is_stale: true, missed_sessions: 2, stale_reason: 'stale_after_missed_session' })),
      });
      await openCompanies();
      const table = await companiesTable();

      const hk = rowOf(table, '0700.HK');
      expect(await within(hk).findByText('Fail')).toBeInTheDocument();
      expect(within(hk).getByText('0')).toBeInTheDocument();
      expect(within(hk).getByText('Stage 2')).toBeInTheDocument();
      expect(within(hk).getByText('VCP · score 0.0 · Not ready')).toBeInTheDocument();
      expect(within(rowOf(table, 'MU')).getByText('Other market')).toBeInTheDocument();
      expect(screen.getByText('Scan of 2026-12-11 · Min · 1 of 1 matched · 0 missing')).toBeInTheDocument();
      expect(screen.getByText('Stale: 2 missed sessions')).toBeInTheDocument();
      expect(economicApi.getEconomicThemeCompanies).toHaveBeenCalledWith(MEMORY, { market: 'HK', generationId: GEN_1 });
    });

    it.each([
      ['not_in_scan', 'Not in this scan'],
      ['symbol_unavailable', 'Symbol unavailable'],
    ])('says Unknown, not Fail, for a company %s', async (reason, text) => {
      serveCompanies({
        HK: companiesView('HK', [scanRow(7, '0700.HK', 'HK', { status: 'unknown', reason })], scanOf('HK')),
      });
      await openCompanies();
      const hk = rowOf(await companiesTable(), '0700.HK');

      expect(await within(hk).findByText('Unknown')).toBeInTheDocument();
      expect(within(hk).getByText(text)).toBeInTheDocument();
      expect(within(hk).queryByText('Fail')).not.toBeInTheDocument();
      expect(within(hk).getAllByText('—')).toHaveLength(3);
    });

    it('lists every company when the market has no completed scan', async () => {
      serveCompanies({
        HK: companiesView('HK', [scanRow(7, '0700.HK', 'HK', { status: 'unknown', reason: 'no_completed_market_scan' })]),
      });
      await openCompanies();
      const table = await companiesTable();

      expect(await screen.findByText('No completed market scan in HK. Scan columns show Unknown.')).toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).getByText('No completed market scan')).toBeInTheDocument();
      expect(within(rowOf(table, 'MU')).getByText('Other market')).toBeInTheDocument();
    });

    it('keeps the companies, Screen and Watchlist working when the scan read fails, and retries it', async () => {
      economicApi.getEconomicThemeCompanies.mockRejectedValueOnce(new Error('Network Error'));
      serveCompanies({
        HK: companiesView('HK', [scanRow(7, '0700.HK', 'HK', { passes: true, rs_rating: 91 })], scanOf('HK')),
      });
      const actions = await openCompanies();

      expect(await screen.findByText(/Could not load scan results for HK/)).toBeInTheDocument();
      expect(screen.getByRole('link', { name: '0700.HK' })).toBeInTheDocument();
      expect(within(actions).getByRole('button', { name: 'Add to watchlist' })).toBeEnabled();
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(await within(rowOf(await companiesTable(), '0700.HK')).findByText('Pass')).toBeInTheDocument();
      expect(screen.queryByText(/Could not load scan results/)).not.toBeInTheDocument();

      fireEvent.click(within(actions).getByRole('button', { name: 'Screen in Scan' }));
      await waitFor(() => expect(location()).toBe('/scan?market=HK&symbols=0700.HK'));
    });

    it('never shows the last market\'s scan rows while the next market loads', async () => {
      Object.assign(marketState, { selectedMarket: 'US' });
      let serveHk;
      economicApi.getEconomicThemeCompanies.mockImplementation((id, { market }) => (market === 'US'
        ? Promise.resolve(companiesView('US', [scanRow(8, 'MU', 'US', { passes: true, rs_rating: 77 })], scanOf('US')))
        : new Promise((resolve) => {
          serveHk = () => resolve(companiesView('HK', [scanRow(7, '0700.HK', 'HK', { passes: false, rs_rating: 12 })], scanOf('HK')));
        })));
      const actions = await openCompanies();
      const table = await companiesTable();
      expect(await within(rowOf(table, 'MU')).findByText('77')).toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).getByText('Other market')).toBeInTheDocument();

      await pickMarket(actions, 'HK · 1 company');

      expect(await screen.findByText('Loading the latest HK scan…')).toBeInTheDocument();
      expect(within(table).queryByText('77')).not.toBeInTheDocument();
      expect(within(table).queryByText('Pass')).not.toBeInTheDocument();
      expect(within(rowOf(table, 'MU')).getByText('Other market')).toBeInTheDocument();
      serveHk();
      expect(await within(rowOf(table, '0700.HK')).findByText('12')).toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).getByText('Fail')).toBeInTheDocument();
    });

    it('clears stale scan cells when a background refresh fails, and restores them on Retry', async () => {
      const hkView = companiesView('HK', [scanRow(7, '0700.HK', 'HK', { passes: true, rs_rating: 91 })], scanOf('HK'));
      economicApi.getEconomicThemeCompanies
        .mockResolvedValueOnce(hkView)
        .mockRejectedValueOnce(new Error('Network Error'))
        .mockResolvedValueOnce(hkView);
      const { queryClient } = renderAt(companiesPath);
      const table = await companiesTable();
      expect(await within(rowOf(table, '0700.HK')).findByText('Pass')).toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).getByText('91')).toBeInTheDocument();

      await act(async () => {
        await queryClient.refetchQueries({ queryKey: ['economicThemeCompanies'] });
      });

      expect(await screen.findByText(/Could not load scan results for HK/)).toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).queryByText('Pass')).not.toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).queryByText('91')).not.toBeInTheDocument();

      fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
      expect(await within(rowOf(table, '0700.HK')).findByText('Pass')).toBeInTheDocument();
      expect(within(rowOf(table, '0700.HK')).getByText('91')).toBeInTheDocument();
    });
  });
});
