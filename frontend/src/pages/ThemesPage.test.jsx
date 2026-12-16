import { StrictMode } from 'react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import ThemesPage from './ThemesPage';
import EconomicThemeDetailPage from '../features/themes/pages/EconomicThemeDetailPage';
import { postThemeEvents } from '../api/telemetry';
import { renderWithProviders } from '../test/renderWithProviders';
import { rotationPayload, rotationTheme } from '../features/themes/rotation/rotationFixtures';

const economicApi = vi.hoisted(() => ({
  getEconomicThemeResearch: vi.fn(),
  getEconomicThemeResearchDetail: vi.fn(),
  getEconomicTaxonomyReview: vi.fn(),
  getEconomicThemeHistory: vi.fn(),
  getEconomicThemeRotation: vi.fn(),
}));

const runtimeState = {
  runtimeReady: true,
  features: { social_signals: false },
};

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => runtimeState,
}));

const marketState = {
  selectableMarkets: ['US', 'HK'],
  selectedMarket: 'US',
};

vi.mock('../contexts/MarketContext', () => ({
  useMarket: () => marketState,
}));

const pipelineState = {
  isPipelineRunning: false,
  lastFinishedAt: 0,
  startPipeline: vi.fn(),
};

vi.mock('../contexts/usePipeline', () => ({
  usePipeline: () => pipelineState,
}));

vi.mock('../api/economicThemes', () => economicApi);

vi.mock('../api/telemetry', () => ({
  postThemeEvents: vi.fn(async () => ({ status: 'stored' })),
}));

vi.mock('../components/Themes/ThemeTaxonomyTable', () => ({
  default: ({ pipeline, categoryFilter }) => (
    <div data-testid="taxonomy">
      {pipeline}:{categoryFilter ?? 'none'}
    </div>
  ),
}));

vi.mock('../components/Themes/ThemeReviewDialog', () => ({
  default: ({ open }) => (open ? <h2>Theme Review</h2> : null),
}));

vi.mock('../components/Themes/ModelSettingsModal', () => ({
  default: () => null,
}));

vi.mock('../components/Themes/ManageSourcesModal', () => ({
  default: ({ open }) => (open ? <h2>Manage Content Sources</h2> : null),
  ManageSourcesContent: () => null,
}));

vi.mock('../features/socialSignals/SocialThemePulse', () => ({
  default: ({ enabled }) => enabled ? <div>Published Social Pulse</div> : null,
}));

vi.mock('../api/themes', () => {
  const getThemeRankings = vi.fn().mockResolvedValue({
    date: '2026-04-09',
    total_themes: 1,
    rankings: [
      {
        theme_cluster_id: 1,
        theme: 'AI Infrastructure',
        rank: 1,
        momentum_score: 84,
        mention_velocity: 1.7,
        mentions_7d: 18,
        basket_rs_vs_spy: 72,
        basket_return_1w: 3.8,
        pct_above_50ma: 78,
        num_constituents: 4,
        top_tickers: ['NVDA', 'AVGO'],
        status: 'trending',
      },
    ],
  });

  return {
    dismissAlert: vi.fn(),
    getAlerts: vi.fn().mockResolvedValue({ total: 0, unread: 0, alerts: [] }),
    getCandidateThemeQueue: vi.fn().mockResolvedValue({ total: 0, items: [] }),
    getEmergingThemes: vi.fn().mockResolvedValue({ count: 0, themes: [] }),
    getFailedItemsCount: vi.fn().mockResolvedValue({ failed_count: 0 }),
    getL1Categories: vi.fn().mockResolvedValue({
      categories: [{ category: 'technology', count: 1 }],
    }),
    getL1Rankings: vi.fn().mockResolvedValue({
      rankings: [{ id: 100, display_name: 'Technology', rank: 1, momentum_score: 80 }],
    }),
    getMergeSuggestions: vi.fn().mockResolvedValue({ total: 0, suggestions: [] }),
    getPipelineObservability: vi.fn().mockResolvedValue({ metrics: {}, alerts: [] }),
    getThemeRankings,
    getThemesBootstrap: vi.fn().mockRejectedValue(new Error('no snapshot')),
    runPipelineAsync: vi.fn(),
    getThemeDetail: vi.fn(),
    getThemeHistory: vi.fn(),
    getThemeRelationshipGraph: vi.fn(),
    getThemeMentions: vi.fn(),
  };
});

const VIEWS = [
  'broad_confirmation',
  'technical_attention',
  'fundamental_attention',
  'narrative_attention',
  'emerging',
];
const unknownRank = {
  eligible: null, reason: 'not_computed', percentile: null, rank: null, tied_count: null,
  rank_reason: 'eligibility_unknown',
};
const ranked = (percentile, rank = 1, tiedCount = 1) => ({
  eligible: true, reason: null, raw_value: percentile, percentile, rank, tied_count: tiedCount,
  rank_reason: null,
});
const ineligible = (reason) => ({
  eligible: false, reason, percentile: null, rank: null, tied_count: null, rank_reason: 'not_eligible',
});

function researchTheme({
  id = 'theme-1',
  name = 'AI Memory',
  rankings = {},
  markets = { US: 2 },
  ...rest
} = {}) {
  return {
    economic_theme_id: id,
    display_name: name,
    mechanism: 'Accelerators lift high-bandwidth demand.',
    lifecycle: 'active',
    aliases: [],
    facets: [],
    rankings: { ...Object.fromEntries(VIEWS.map((view) => [view, unknownRank])), ...rankings },
    evidence: { direct_observation_count: 4, derived_observation_count: 2, source_family_count: 3 },
    exposure: {
      security_count: Object.values(markets).reduce((sum, count) => sum + count, 0),
      markets: Object.keys(markets).sort(),
      security_count_by_market: markets,
    },
    ...rest,
  };
}

function researchList(generationId, themes, authority = 'economic', cohorts = {}) {
  return {
    generation_id: generationId,
    published_at: '2026-12-12T14:30:00+00:00',
    generation: { authority_mode: authority },
    ranking_cohorts: Object.fromEntries(
      VIEWS.map((view) => [view, { status: 'known', size: themes.length, ...cohorts[view] }]),
    ),
    themes,
  };
}

function researchDetail(generationId, theme, { definition = 'AI-driven memory demand.', symbols = [] } = {}) {
  return {
    generation_id: generationId,
    requested_economic_theme_id: theme.economic_theme_id,
    economic_theme_id: theme.economic_theme_id,
    ranking_cohorts: { broad_confirmation: { status: 'known', size: 1 } },
    theme: {
      ...theme,
      definition,
      relationships: [],
      signals: [],
      developments: [],
      exposures: symbols.map((symbol, index) => ({
        security_id: index + 1,
        canonical_symbol: symbol,
        market: symbol.endsWith('.HK') ? 'HK' : 'US',
        exposures: [{ exposure_kind: 'direct' }],
      })),
    },
  };
}

function LocationProbe() {
  return <output data-testid="location">{useLocation().search}</output>;
}

const themeRoutes = (
  <Routes>
    <Route path="/themes" element={<ThemesPage />} />
    <Route path="/themes/:themeId" element={<EconomicThemeDetailPage />} />
  </Routes>
);

function renderPage(entry = '/themes') {
  return renderWithProviders(
    <MemoryRouter initialEntries={[entry]}>
      {themeRoutes}
      <LocationProbe />
    </MemoryRouter>,
  );
}

describe('ThemesPage', () => {
  beforeEach(() => {
    vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    localStorage.clear();
    sessionStorage.clear();
    postThemeEvents.mockReset();
    postThemeEvents.mockResolvedValue({ status: 'stored' });
    runtimeState.runtimeReady = true;
    runtimeState.features = { social_signals: false };
    delete runtimeState.capabilities;
    delete runtimeState.supportedMarkets;
    pipelineState.isPipelineRunning = false;
    pipelineState.lastFinishedAt = 0;
    pipelineState.startPipeline.mockReset();
    economicApi.getEconomicThemeResearch.mockReset();
    economicApi.getEconomicThemeResearch.mockRejectedValue(new Error('not configured'));
    economicApi.getEconomicThemeResearchDetail.mockReset();
    economicApi.getEconomicTaxonomyReview.mockReset();
    economicApi.getEconomicTaxonomyReview.mockResolvedValue(null);
    economicApi.getEconomicThemeHistory.mockReset();
    economicApi.getEconomicThemeHistory.mockResolvedValue({ generations: [], gaps: [] });
    economicApi.getEconomicThemeRotation.mockReset();
  });

  it('resets grouped category filter when pipeline toggles', async () => {
    renderPage();
    expect(await screen.findByTestId('taxonomy', {}, { timeout: 5000 })).toHaveTextContent('technical:none');

    await screen.findByText(/technology \(1\)/i, {}, { timeout: 5000 });
    fireEvent.click(screen.getByRole('button', { name: /technology \(1\)/i }));
    expect(screen.getByTestId('taxonomy')).toHaveTextContent('technical:technology');

    fireEvent.click(screen.getByRole('button', { name: /fundamental/i }));
    expect(await screen.findByTestId('taxonomy', {}, { timeout: 5000 })).toHaveTextContent('fundamental:none');
  });

  it('supports flat-view switch and opens review surface', async () => {
    renderPage();
    fireEvent.click(await screen.findByRole('button', { name: 'All Themes' }));

    await waitFor(() => {
      expect(screen.getByText('Theme Rankings')).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole('button', { name: 'Review' }));
    expect(screen.getByText('Theme Review')).toBeInTheDocument();
  });

  it('adds display-only Social Pulse without changing the Theme ranking surface', async () => {
    runtimeState.features = { social_signals: true };
    renderPage();
    expect(await screen.findByText('Published Social Pulse')).toBeInTheDocument();
    expect(await screen.findByTestId('taxonomy')).toHaveTextContent('technical:none');
  });

  it('offers no following on the legacy themes page', async () => {
    renderPage();

    expect(await screen.findByTestId('taxonomy', {}, { timeout: 5000 })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: /^Follow/ })).toBeNull();
  });

  it('shows the economic overview as trending themes without UUID headings or per-row gaps', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [
      researchTheme({
        rankings: {
          broad_confirmation: ranked(89, 2, 3),
          technical_attention: ranked(0, 3),
          emerging: ineligible('lifecycle_not_emerging'),
          fundamental_attention: ineligible('requires_two_channels_and_two_direct_source_families'),
        },
      }),
      researchTheme({ id: 'theme-2', name: 'Copper Supply', markets: {} }),
    ]));

    renderPage();

    expect(await screen.findByRole('heading', { name: 'Economic Themes' })).toBeInTheDocument();
    expect(screen.getByText(/Updated Dec 12, 2026, 14:30 UTC · 2 themes tracked · ranks are global across markets$/))
      .toBeInTheDocument();
    expect(screen.queryByText(/generation-1/)).not.toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Trending 1', selected: true })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Fundamentals 0' })).toBeInTheDocument();
    const [row] = within(screen.getByRole('list', { name: 'Themes ranked by Trending' })).getAllByRole('listitem');
    expect(within(row).getByRole('button', { name: 'AI Memory' })).toBeInTheDocument();
    expect(row).toHaveTextContent(/^2Confirmedtie ×3/);
    expect(row).toHaveTextContent('2 stocks · 3 sources');
    expect(within(row).getByRole('img', { name: /Technicals: #3 of 2 · 0 pct/ })).toBeInTheDocument();
    expect(within(row).getByRole('img', { name: /Fundamentals: not ranked/ })).toBeInTheDocument();
    expect(screen.queryByText(/Limited evidence|Not applicable/)).not.toBeInTheDocument();
    expect(screen.getByText('1 early mention')).toBeInTheDocument();
    expect(screen.getByText(/1 has no listed stocks/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Copper Supply: No listed stocks' })).toBeInTheDocument();
    expect(screen.getByText('Top theme').parentElement).toHaveTextContent('AI Memory');
    expect(screen.getByText('Top theme').parentElement).toHaveTextContent('Confirmed #2 of 2 · tie ×3 · 2 stocks');
    expect(screen.queryByText(/21d vs/)).not.toBeInTheDocument();
    expect(screen.queryByText(/Biggest moves/)).not.toBeInTheDocument();
    expect(screen.queryByTestId('taxonomy')).not.toBeInTheDocument();
    expect(economicApi.getEconomicTaxonomyReview).not.toHaveBeenCalled();
  });

  it('explains an empty lens once with its cohort counts and leads back to trending', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [
      researchTheme({
        rankings: {
          narrative_attention: ranked(100, 1),
          fundamental_attention: ineligible('no_selected_support'),
        },
      }),
    ], 'economic', { fundamental_attention: { size: 0, ineligible_reasons: { no_selected_support: 1 } } }));

    renderPage();

    expect(await screen.findByText(/Early read: only News flow is ranking themes so far/)).toBeInTheDocument();
    expect(screen.getByText(/Fundamentals and Technicals have no ranked themes yet, so nothing can be Confirmed/))
      .toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: 'Fundamentals 0' }));
    expect(screen.getByText('No theme is ranked by Fundamentals yet')).toBeInTheDocument();
    expect(screen.getByText('1 theme: no evidence in the scoring window')).toBeInTheDocument();
    expect(screen.queryByRole('list', { name: /Themes ranked by/ })).not.toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('?lens=fundamental_attention');
    fireEvent.click(screen.getByRole('button', { name: 'See 1 trending theme' }));
    expect(screen.getByRole('list', { name: 'Themes ranked by Trending' })).toBeInTheDocument();
    expect(screen.getByTestId('location')).toBeEmptyDOMElement();
  });

  it('shows tickers, price checks and rank moves once the list publishes them', async () => {
    const summary = (rel21, rel5 = 0) => ({
      market: 'US', as_of_date: '2026-12-11', benchmark_symbol: 'SPY', eligible_count: 2, priced_count: 2,
      single_stock: false, rel_return_5d: rel5, rel_return_21d: rel21, rel_return_63d: null, reason: null,
    });
    economicApi.getEconomicThemeResearch.mockResolvedValue({
      ...researchList('generation-1', [
        researchTheme({
          id: 'inference',
          name: 'Inference',
          rankings: { narrative_attention: ranked(100, 1) },
          top_symbols: [{ symbol: 'CBRS', market: 'US' }, { symbol: 'NVDA', market: 'US' }],
          market_summary: summary(-4, 1.5),
          rank_change: { narrative_attention: { previous_rank: 4, delta: 3, previous_published_at: '2026-12-05T00:00:00Z' } },
          first_seen_at: '2026-12-10T00:00:00Z',
          channel_activity: { narrative_attention: 2, fundamental_attention: null, technical_attention: null },
        }),
        researchTheme({
          id: 'optics',
          name: 'Optics',
          rankings: { narrative_attention: ranked(50, 2) },
          market_summary: summary(2.5),
          rank_change: { narrative_attention: { previous_rank: 2, delta: 0, previous_published_at: '2026-12-05T00:00:00Z' } },
        }),
        researchTheme({ id: 'gap', name: 'Gap Theme', rankings: { narrative_attention: ranked(0, 3) }, market_summary: null, rank_change: null }),
      ]),
      history_window: { unchanged_since: null, has_gap: false, publications_count: 21 },
    });

    renderPage();

    const list = await screen.findByRole('list', { name: 'Themes ranked by Trending' });
    const [inference, optics, gap] = within(list).getAllByRole('listitem');
    expect(inference).toHaveTextContent('Inference');
    expect(within(inference).getByText('New')).toBeInTheDocument();
    expect(within(inference).getByText('CBRS')).toBeInTheDocument();
    expect(within(inference).getByText('-4.0 pp')).toBeInTheDocument();
    expect(within(inference).getByText('21d vs SPY')).toBeInTheDocument();
    expect(within(inference).getByText('▲ 3 places')).toBeInTheDocument();
    expect(within(inference).getByRole('img', { name: /News flow: #1 of 3 · 100 pct · active on 2 days/ })).toBeInTheDocument();
    expect(within(optics).getByText('no change')).toBeInTheDocument();
    expect(within(gap).getByText('no price check')).toBeInTheDocument();
    expect(within(gap).queryByText(/no change|place/)).not.toBeInTheDocument();
    expect(screen.getByText(/ranks are global across markets; price checks are US$/)).toBeInTheDocument();
    expect(screen.getByText('Beating SPY · 21d').parentElement).toHaveTextContent('1 of 2');
    expect(screen.getByText('Beating SPY · 21d').parentElement).toHaveTextContent('1 of 2 over 5d');
    expect(screen.getByText('Rank moves · 7d').parentElement).toHaveTextContent('1▲ 0▼');
    expect(screen.queryByText('Top theme')).not.toBeInTheDocument();
    expect(screen.getByText('Biggest moves · 7d').parentElement).toHaveTextContent('Inference▲3');

    fireEvent.change(screen.getByLabelText('Search themes'), { target: { value: 'nvda' } });
    expect(within(screen.getByRole('list', { name: 'Themes ranked by Trending' })).getAllByRole('listitem'))
      .toHaveLength(1);

    fireEvent.click(screen.getByRole('tab', { name: 'All mentions 3' }));
    const table = screen.getByRole('table', { name: 'Economic themes' });
    expect(within(table).getByRole('columnheader', { name: '21d vs SPY' })).toBeInTheDocument();
  });

  it('says ranks stalled once, and never reads a history gap as no change', async () => {
    const theme = (rankChange) => researchTheme({ rankings: { narrative_attention: ranked(100, 1) }, rank_change: rankChange });
    economicApi.getEconomicThemeResearch.mockResolvedValueOnce({
      ...researchList('generation-1', [theme({ narrative_attention: { previous_rank: 1, delta: 0 } })]),
      history_window: { unchanged_since: '2026-12-08T01:00:00Z', has_gap: false, publications_count: 21 },
    });
    const { unmount } = renderPage();
    expect(await screen.findByText(
      'No rank changes since Dec 8 (21 publications). New evidence may not be arriving.',
    )).toBeInTheDocument();
    expect(screen.getByText('Rank moves · 7d').parentElement).toHaveTextContent('Noneunchanged since Dec 8');
    unmount();

    economicApi.getEconomicThemeResearch.mockResolvedValueOnce({
      ...researchList('generation-2', [theme(null)]),
      history_window: { unchanged_since: '2026-12-08T01:00:00Z', has_gap: true, publications_count: 21 },
    });
    renderPage();
    expect(await screen.findByText('Rank moves · 7d')).toBeInTheDocument();
    expect(screen.getByText('Rank moves · 7d').parentElement).toHaveTextContent('Unknownrank history has a gap');
    expect(screen.queryByText(/No rank changes since/)).not.toBeInTheDocument();
    expect(screen.queryByText(/no change/)).not.toBeInTheDocument();
  });

  it('keeps sources and taxonomy review reachable under Manage', async () => {
    // #471: ingested sources still feed economic evidence after cutover.
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', []));

    renderPage();

    expect(await screen.findByText('This publication has no economic themes.')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Content sources' })).not.toBeInTheDocument();
    fireEvent.click(screen.getByText('How rankings work'));
    fireEvent.click(screen.getByRole('button', { name: 'Manage taxonomy' }));
    await waitFor(() => expect(economicApi.getEconomicTaxonomyReview).toHaveBeenCalledWith({
      generationId: 'generation-1',
    }));
    const refresh = screen.getByRole('button', { name: 'Refresh taxonomy review' });
    await waitFor(() => expect(refresh).toBeEnabled());
    fireEvent.click(refresh);
    await waitFor(() => expect(economicApi.getEconomicTaxonomyReview).toHaveBeenCalledTimes(2));
    fireEvent.click(screen.getByRole('button', { name: 'Content sources' }));
    expect(screen.getByRole('heading', { name: 'Manage Content Sources' })).toBeInTheDocument();
  });

  it('sorts All mentions, filters a market and searches in the URL, then reopens with selection kept', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [
      researchTheme({ id: 'memory', name: 'AI Memory', rankings: { broad_confirmation: ranked(90) }, markets: { HK: 1, US: 2 } }),
      researchTheme({ id: 'copper', name: 'Copper Supply', rankings: { broad_confirmation: ranked(40, 2) } }),
      researchTheme({ id: 'grid', name: 'Grid Buildout', markets: { HK: 3 } }),
    ]));
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      researchDetail(generationId, researchTheme({ id, name: 'AI Memory' }))
    ));
    const rowNames = () => within(screen.getByRole('table', { name: 'Economic themes' }))
      .getAllByRole('row').slice(1).map((row) => within(row).getByRole('button').textContent);

    renderPage();

    fireEvent.click(await screen.findByRole('tab', { name: 'All mentions 3' }));
    expect(rowNames()).toEqual(['AI Memory', 'Copper Supply', 'Grid Buildout']);

    fireEvent.click(screen.getByRole('button', { name: 'Theme' }));
    fireEvent.click(screen.getByRole('button', { name: 'Theme' }));
    expect(rowNames()).toEqual(['Grid Buildout', 'Copper Supply', 'AI Memory']);
    expect(screen.getByTestId('location')).toHaveTextContent('?lens=all&sort=display_name&dir=desc');

    fireEvent.change(screen.getByLabelText('Market'), { target: { value: 'HK' } });
    expect(rowNames()).toEqual(['Grid Buildout', 'AI Memory']);
    expect(screen.getByText(/ranks are global across markets; stock counts are HK$/)).toBeInTheDocument();
    const memoryRow = screen.getByRole('button', { name: 'AI Memory' }).closest('tr');
    expect(within(memoryRow).getAllByRole('cell').map((cell) => cell.textContent).slice(2, 4)).toEqual(['Confirmed #1', '1']);

    fireEvent.change(screen.getByLabelText('Search themes'), { target: { value: 'memory ' } });
    expect(rowNames()).toEqual(['AI Memory']);
    expect(screen.getByLabelText('Search themes')).toHaveValue('memory ');

    window.scrollY = 640;
    fireEvent.click(screen.getByRole('button', { name: 'AI Memory' }));
    expect(await screen.findByText('AI-driven memory demand.')).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('?generation=generation-1');
    window.scrollTo.mockClear();
    fireEvent.click(screen.getByRole('link', { name: 'Back to Economic Themes' }));
    expect(await screen.findByRole('table', { name: 'Economic themes' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'AI Memory' }).closest('tr')).toHaveClass('Mui-selected');
    expect(screen.getByTestId('location')).toHaveTextContent(
      '?q=memory+&market=HK&lens=all&sort=display_name&dir=desc',
    );
    expect(window.scrollTo).toHaveBeenLastCalledWith(0, 640);
    window.scrollY = 0;
  });

  it('opens a legacy sorted link on All mentions and clears its filters', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [
      researchTheme({ id: 'memory', name: 'AI Memory' }),
      researchTheme({ id: 'copper', name: 'Copper Supply' }),
    ]));

    renderPage('/themes?q=nickel&view=cards&sort=display_name');

    expect(await screen.findByText('No themes match these filters.')).toBeInTheDocument();
    expect(screen.getByLabelText('Search themes')).toHaveValue('nickel');
    expect(screen.getByRole('tab', { name: 'All mentions 2', selected: true })).toBeInTheDocument();
    fireEvent.click(screen.getAllByRole('button', { name: 'Reset filters' })[0]);
    expect(await screen.findByRole('button', { name: 'AI Memory' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Copper Supply' })).toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('?lens=all&sort=display_name');
  });

  it('opens rotation from the URL and keeps it beside the overview filters', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue({
      ...researchList('generation-1', [
        researchTheme({ id: 'memory', name: 'AI Memory' }),
        researchTheme({ id: 'copper', name: 'Copper Supply' }),
      ]),
      market: 'HK',
    });
    economicApi.getEconomicThemeRotation.mockResolvedValue(rotationPayload([
      rotationTheme('memory', { fund: 80, tech: 30 }),
      rotationTheme('copper', { fund: 40, tech: 60 }),
    ]));

    renderPage('/themes?view=rotation&lifecycle=active');

    const rotationTable = await screen.findByRole('table', { name: 'Theme rotation' });
    expect(within(rotationTable).getAllByRole('row')).toHaveLength(3);
    expect(screen.getByRole('button', { name: 'Rotation', pressed: true })).toBeInTheDocument();
    expect(screen.queryByRole('tablist', { name: 'Ranking lens' })).not.toBeInTheDocument();
    expect(economicApi.getEconomicThemeRotation).toHaveBeenCalledWith({ market: 'HK', generationId: 'generation-1' });

    fireEvent.change(screen.getByLabelText('Search themes'), { target: { value: 'copper' } });
    await waitFor(() => expect(within(screen.getByRole('table', { name: 'Theme rotation' })).getAllByRole('row')).toHaveLength(2));
    expect(screen.getByTestId('location')).toHaveTextContent('?q=copper&lifecycle=active&view=rotation');

    fireEvent.click(screen.getByRole('button', { name: 'Rankings' }));
    expect(screen.getByTestId('location')).toHaveTextContent(/^\?q=copper&lifecycle=active$/);
    expect(await screen.findByRole('tablist', { name: 'Ranking lens' })).toBeInTheDocument();
  });

  it('opens a legacy metric sort on its lens tab', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [
      researchTheme({ rankings: { narrative_attention: ranked(80, 1) } }),
    ]));

    renderPage('/themes?sort=narrative_attention&dir=desc');

    expect(await screen.findByRole('tab', { name: 'News flow 1', selected: true })).toBeInTheDocument();
    expect(screen.getByRole('list', { name: 'Themes ranked by News flow' })).toHaveTextContent('1of 1');
  });

  it('keeps economic authority and offers a retry when a refresh fails', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemeResearch
      .mockResolvedValueOnce(researchList('generation-1', [researchTheme()]))
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValue(researchList('generation-2', [researchTheme({ name: 'AI Memory Infrastructure' })]));

    const { unmount } = renderPage();
    await screen.findByText('AI Memory');
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });

    expect(await screen.findByText(/Could not check for a newer publication/)).toBeInTheDocument();
    expect(screen.getByText('AI Memory')).toBeInTheDocument();
    expect(screen.queryByTestId('taxonomy')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('AI Memory Infrastructure')).toBeInTheDocument();
    expect(screen.queryByText(/Could not check for a newer publication/)).not.toBeInTheDocument();
    unmount();
    vi.useRealTimers();
  });

  it('keeps economic authority and offers retry when switching market filter fails', async () => {
    const usAndHk = researchTheme({
      exposure: {
        exposure_count: 2,
        security_count: 2,
        unresolved_exposure_count: 0,
        markets: ['US', 'HK'],
        security_count_by_market: { US: 1, HK: 1 },
        exposure_kind_counts: { constituent: 2 },
      },
    });
    economicApi.getEconomicThemeResearch
      .mockResolvedValueOnce(researchList('generation-1', [usAndHk]))
      .mockRejectedValueOnce(new Error('HK fetch down'))
      .mockResolvedValueOnce({ ...researchList('generation-1', [usAndHk]), market: 'HK' });

    renderPage();
    await screen.findByText('AI Memory');

    fireEvent.change(screen.getByLabelText('Market'), { target: { value: 'HK' } });
    expect(await screen.findByText(/Could not check for a newer publication/)).toBeInTheDocument();
    expect(economicApi.getEconomicThemeResearch).toHaveBeenCalledWith({ market: 'HK' });
    expect(screen.getByRole('heading', { name: 'Economic Themes' })).toBeInTheDocument();
    expect(screen.queryByTestId('taxonomy')).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    await waitFor(() => expect(screen.queryByText(/Could not check for a newer publication/)).not.toBeInTheDocument());
  });

  it('uses priced counts for 5d and shows a dash when trending themes have no 21d prices', async () => {
    const priced5Only = researchTheme({
      id: 'theme-1',
      name: 'AI Memory',
      rankings: { narrative_attention: ranked(100, 1) },
      market_summary: {
        market: 'US',
        as_of_date: '2026-12-11',
        benchmark_symbol: 'SPY',
        eligible_count: 2,
        priced_count: 2,
        single_stock: false,
        rel_return_5d: 1.5,
        rel_return_21d: null,
        rel_return_63d: null,
        median_rs_rating: null,
        scan_id: null,
        scan_is_stale: null,
        reason: 'no_priced_members',
      },
    });
    const unpriced = researchTheme({
      id: 'theme-2',
      name: 'Grid Buildout',
      rankings: { narrative_attention: ranked(50, 2) },
      market_summary: {
        market: 'US',
        as_of_date: '2026-12-11',
        benchmark_symbol: 'SPY',
        eligible_count: 1,
        priced_count: 0,
        single_stock: true,
        rel_return_5d: null,
        rel_return_21d: null,
        rel_return_63d: null,
        median_rs_rating: null,
        scan_id: null,
        scan_is_stale: null,
        reason: 'no_priced_members',
      },
    });
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [priced5Only, unpriced]));

    renderPage();
    expect(await screen.findByText('Beating SPY · 21d')).toBeInTheDocument();
    expect(screen.getByText('1 of 1 over 5d · 1 single-stock')).toBeInTheDocument();
    expect(screen.queryByText('0 of 0')).not.toBeInTheDocument();
  });

  it('retries a theme detail that failed to load', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList('generation-1', [researchTheme()]));
    economicApi.getEconomicThemeResearchDetail
      .mockRejectedValueOnce(new Error('down'))
      .mockImplementation(async (id, { generationId }) => researchDetail(generationId, researchTheme()));

    renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    expect(await screen.findByText(/Could not load this theme/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('AI-driven memory demand.')).toBeInTheDocument();
  });

  it('switches to a newly published economic generation while mounted', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemeResearch
      .mockResolvedValueOnce(researchList('generation-legacy', [], 'dual'))
      .mockResolvedValueOnce(researchList('generation-economic', [researchTheme()]));

    const { unmount } = renderPage();
    expect(await screen.findByTestId('taxonomy')).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });

    await waitFor(() => expect(economicApi.getEconomicThemeResearch).toHaveBeenCalledTimes(2));
    expect(await screen.findByRole('heading', { name: 'Economic Themes' })).toBeInTheDocument();
    expect(screen.queryByTestId('taxonomy')).not.toBeInTheDocument();

    unmount();
    vi.useRealTimers();
  });

  it('offers an open theme the new generation once it publishes', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    const original = researchTheme();
    const renamed = researchTheme({ name: 'AI Memory Infrastructure', lifecycle: 'established' });
    economicApi.getEconomicThemeResearch
      .mockResolvedValueOnce(researchList('generation-1', [original]))
      .mockResolvedValueOnce(researchList('generation-2', [renamed]));
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      generationId === 'generation-1'
        ? researchDetail(generationId, original, { definition: 'Original definition.' })
        : researchDetail(generationId, renamed, { definition: 'Updated definition.' })
    ));

    const { unmount } = renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    expect(await screen.findByText('Original definition.')).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });

    fireEvent.click(await screen.findByRole('button', { name: 'Refresh' }));
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory Infrastructure' })).toBeInTheDocument();
    expect(screen.getByText('Updated definition.')).toBeInTheDocument();
    expect(screen.queryByText('Original definition.')).not.toBeInTheDocument();
    expect(screen.getByTestId('location')).toHaveTextContent('?generation=generation-2');

    unmount();
    vi.useRealTimers();
  });

  it('refetches observability alongside rankings when clicking Refresh', async () => {
    const themesApi = await import('../api/themes');
    themesApi.getPipelineObservability.mockClear();

    renderPage();
    expect(await screen.findByTestId('taxonomy', {}, { timeout: 5000 })).toBeInTheDocument();
    await waitFor(() => expect(themesApi.getPipelineObservability).toHaveBeenCalledTimes(1));

    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));
    await waitFor(() => expect(themesApi.getPipelineObservability).toHaveBeenCalledTimes(2));
  });

  it('refetches flat theme rankings and observability after bootstrap settles when a run already finished', async () => {
    const themesApi = await import('../api/themes');
    localStorage.setItem('themeView', 'flat');
    pipelineState.lastFinishedAt = Date.now();
    themesApi.getThemeRankings.mockClear();
    themesApi.getPipelineObservability.mockClear();
    themesApi.getThemesBootstrap.mockResolvedValueOnce({
      is_stale: false,
      payload: {
        rankings: { date: '2026-04-08', total_themes: 0, rankings: [] },
        observability: { metrics: {}, alerts: [] },
      },
    });

    renderPage();
    await waitFor(() => expect(themesApi.getThemeRankings).toHaveBeenCalledTimes(1));
    await waitFor(() => expect(themesApi.getPipelineObservability).toHaveBeenCalledTimes(1));
  });
});

describe('ThemesPage measurement', () => {
  const GEN_1 = '30000000-0000-4000-8000-000000000001';
  const GEN_2 = '30000000-0000-4000-8000-000000000002';
  const MEMORY = '20000000-0000-4000-8000-000000000001';
  const memory = researchTheme({ id: MEMORY });
  const membersByGeneration = {};
  const catalog = (generationId, symbols, authority = 'economic') => {
    membersByGeneration[generationId] = symbols;
    return researchList(generationId, [memory], authority);
  };
  const sent = () => postThemeEvents.mock.calls.flatMap(([batch]) => batch);
  const sentNames = () => sent().map((event) => event.event);
  const selection = () => JSON.parse(sessionStorage.getItem('themeMeasurement.selection.v1'));
  let visibility;

  beforeEach(() => {
    vi.spyOn(window, 'scrollTo').mockImplementation(() => {});
    localStorage.clear();
    sessionStorage.clear();
    postThemeEvents.mockReset();
    postThemeEvents.mockResolvedValue({ status: 'stored' });
    visibility = 'visible';
    vi.spyOn(document, 'visibilityState', 'get').mockImplementation(() => visibility);
    runtimeState.runtimeReady = true;
    runtimeState.features = { themes: true, social_signals: false };
    runtimeState.supportedMarkets = ['US', 'HK'];
    runtimeState.capabilities = {
      theme_measurement: {
        enabled: true,
        workspace_stage: 'control',
        schema_version: 1,
        environment: 'production',
        release: '147c2705',
        device_keys_allowed: false,
        experiment_salt: null,
      },
    };
    economicApi.getEconomicThemeResearch.mockReset();
    economicApi.getEconomicThemeResearchDetail.mockReset();
    economicApi.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => (
      researchDetail(generationId, memory, { symbols: membersByGeneration[generationId] })
    ));
    economicApi.getEconomicTaxonomyReview.mockReset();
    economicApi.getEconomicTaxonomyReview.mockResolvedValue(null);
  });

  it('enters once, opens a theme once per click and pins its generation', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemeResearch
      .mockResolvedValueOnce(catalog(GEN_1, ['MU', '0700.HK']))
      .mockResolvedValue(catalog(GEN_2, ['NVDA']));

    const { unmount } = renderWithProviders(
      <StrictMode><MemoryRouter initialEntries={['/themes']}>{themeRoutes}</MemoryRouter></StrictMode>,
    );
    fireEvent.click(await screen.findByText('AI Memory'));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });
    expect(await screen.findByText(/Newer publication available/)).toBeInTheDocument();

    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready', 'theme_open']));
    expect(sent()[1]).toMatchObject({ generation_id: GEN_1, eligible_count: 1 });
    expect(sent()[2]).toMatchObject({ surface: 'overview', theme_id: MEMORY, generation_id: GEN_1 });
    expect(selection()).toMatchObject({
      themeId: MEMORY, generationId: GEN_1, members: ['MU', '0700.HK'],
    });
    unmount();
    vi.useRealTimers();
  });

  it('also records the canonical theme when the opened one was merged into it', async () => {
    const COPPER = '20000000-0000-4000-8000-000000000002';
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU']));
    economicApi.getEconomicThemeResearchDetail.mockResolvedValue({
      ...researchDetail(GEN_1, researchTheme({ id: COPPER, name: 'Copper Supply' }), { symbols: ['FCX'] }),
      requested_economic_theme_id: MEMORY,
    });

    renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    expect(await screen.findByText(/merged into this one/)).toBeInTheDocument();

    await waitFor(() => expect(selection()).toMatchObject({ themeId: COPPER, generationId: GEN_1, members: ['FCX'] }));
    await waitFor(() => expect(sent().map(({ event, surface, theme_id: themeId }) => [event, surface, themeId])).toEqual([
      ['entry', 'overview', undefined],
      ['catalog_ready', 'overview', undefined],
      ['theme_open', 'overview', MEMORY],
      ['theme_open', 'detail', COPPER],
    ]));
  });

  it('enters a hidden page only once it becomes visible', async () => {
    visibility = 'hidden';
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU']));

    renderPage();
    await screen.findByText('AI Memory');
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    expect(postThemeEvents).not.toHaveBeenCalled();

    visibility = 'visible';
    act(() => { document.dispatchEvent(new Event('visibilitychange')); });
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
  });

  it.each([
    ['legacy authority', () => economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU'], 'dual'))],
    ['measurement off', () => {
      runtimeState.capabilities.theme_measurement.enabled = false;
      economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU']));
    }],
    ['no measurement runtime', () => {
      runtimeState.capabilities = {};
      economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU']));
    }],
  ])('records and stores nothing under %s', async (_, arrange) => {
    arrange();
    renderPage();
    const card = await screen.findByText(/^(AI Memory|technical:none)$/, {}, { timeout: 5000 });
    if (card.textContent === 'AI Memory') fireEvent.click(card);
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    expect(postThemeEvents).not.toHaveBeenCalled();
    expect(selection()).toBeNull();
  });

  it('keeps the page usable while ingestion is down', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    postThemeEvents.mockRejectedValue(new Error('Network Error'));
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU']));

    const { unmount } = renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    expect(await screen.findByRole('heading', { level: 1, name: 'AI Memory' })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('link', { name: 'Back to Economic Themes' }));
    expect(await screen.findByRole('heading', { name: 'Economic Themes' })).toBeInTheDocument();

    // Retries are bounded and end without touching the page.
    await act(async () => { await vi.advanceTimersByTimeAsync(20_000); });
    const attempts = postThemeEvents.mock.calls.length;
    await act(async () => { await vi.advanceTimersByTimeAsync(20_000); });
    expect(postThemeEvents.mock.calls.length).toBe(attempts);
    unmount();
    vi.useRealTimers();
  });

  it('does not count a background refetch after the session lapses as a visit', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU']));
    const { unmount } = renderPage();
    await screen.findByText('AI Memory');
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));

    // The tab sits visible and idle past the session, then Beat publishes.
    await act(async () => { await vi.advanceTimersByTimeAsync(31 * 60_000); });
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_2, ['MU', 'NVDA']));
    await act(async () => { await vi.advanceTimersByTimeAsync(3 * 60_000); });

    expect(await economicApi.getEconomicThemeResearch.mock.results.at(-1).value).toMatchObject({ generation_id: GEN_2 });
    expect(sentNames()).toEqual(['entry', 'catalog_ready']);
    unmount();
    vi.useRealTimers();
  });

  it('records the catalog once it recovers from a failed first load in a fresh tab', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemeResearch
      .mockRejectedValueOnce(new Error('down'))
      .mockResolvedValue(catalog(GEN_1, ['MU']));
    const { unmount } = renderPage();
    await act(async () => { await vi.advanceTimersByTimeAsync(1_000); });
    expect(postThemeEvents).not.toHaveBeenCalled();

    await act(async () => { await vi.advanceTimersByTimeAsync(61_000); });

    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
    unmount();
    vi.useRealTimers();
  });

  it('does not count failed polls of a catalog that never loaded as visits', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemeResearch.mockResolvedValueOnce(catalog(GEN_1, ['MU']));
    const first = renderPage();
    await screen.findByText('AI Memory');
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
    first.unmount();

    // A later mount whose catalog never loads, left idle past the session.
    economicApi.getEconomicThemeResearch.mockRejectedValue(new Error('down'));
    const { unmount } = renderPage();
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready', 'catalog_error']));
    await act(async () => { await vi.advanceTimersByTimeAsync(31 * 60_000); });
    // A refetch with no data goes back to pending, so render that state apart.
    let fail;
    economicApi.getEconomicThemeResearch.mockImplementation(
      () => new Promise((_resolve, reject) => { fail = reject; }),
    );
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });
    await act(async () => { fail(new Error('down')); });
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });

    expect(sentNames()).toEqual(['entry', 'catalog_ready', 'catalog_error']);
    unmount();
    vi.useRealTimers();
  });

  it('pins the theme selection when a failed detail load succeeds on retry', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValue(catalog(GEN_1, ['MU', '0700.HK']));
    economicApi.getEconomicThemeResearchDetail.mockRejectedValueOnce(new Error('detail down'));

    renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    const retry = await screen.findByRole('button', { name: 'Retry' });
    expect(selection()).toMatchObject({ themeId: MEMORY, generationId: GEN_1, members: [] });

    fireEvent.click(retry);
    await waitFor(() => expect(selection()).toMatchObject({
      themeId: MEMORY, generationId: GEN_1, members: ['MU', '0700.HK'],
    }));
    expect(sentNames()).toEqual(['entry', 'catalog_ready', 'theme_open']);
  });

  it('replaces the previous theme selection immediately when a newly opened theme detail fails', async () => {
    const COPPER = '20000000-0000-4000-8000-000000000002';
    const copper = researchTheme({ id: COPPER, name: 'Copper Supply' });
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList(GEN_1, [memory, copper]));
    economicApi.getEconomicThemeResearchDetail.mockImplementation((id, { generationId }) => (
      id === MEMORY
        ? Promise.resolve(researchDetail(generationId, memory, { symbols: ['MU'] }))
        : Promise.reject(new Error('copper detail down'))
    ));

    renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    await waitFor(() => expect(selection()).toMatchObject({
      themeId: MEMORY, generationId: GEN_1, members: ['MU'],
    }));
    fireEvent.click(screen.getByRole('link', { name: 'Back to Economic Themes' }));

    fireEvent.click(await screen.findByText('Copper Supply'));
    await screen.findByRole('button', { name: 'Retry' });
    expect(selection()).toMatchObject({
      themeId: COPPER, generationId: GEN_1, members: [],
    });
  });

  it('ignores a late theme detail from an unmounted page so it cannot overwrite a newer selection', async () => {
    const COPPER = '20000000-0000-4000-8000-000000000002';
    const copper = researchTheme({ id: COPPER, name: 'Copper Supply' });
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList(GEN_1, [memory, copper]));

    let resolveMemory;
    economicApi.getEconomicThemeResearchDetail.mockImplementation((id, { generationId }) => {
      if (id === MEMORY) {
        return new Promise((resolve) => { resolveMemory = resolve; });
      }
      return Promise.resolve(researchDetail(generationId, copper, { symbols: ['FCX'] }));
    });

    const first = renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    first.unmount();

    const second = renderPage();
    fireEvent.click(await screen.findByText('Copper Supply'));
    await waitFor(() => expect(selection()).toMatchObject({
      themeId: COPPER, generationId: GEN_1, members: ['FCX'],
    }));

    await act(async () => {
      resolveMemory(researchDetail(GEN_1, memory, { symbols: ['MU'] }));
    });
    expect(selection()).toMatchObject({
      themeId: COPPER, generationId: GEN_1, members: ['FCX'],
    });
    second.unmount();
  });

  it('records a failed catalog load in a tab that saw economic authority', async () => {
    economicApi.getEconomicThemeResearch.mockResolvedValueOnce(catalog(GEN_1, ['MU']));
    const first = renderPage();
    await screen.findByText('AI Memory');
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
    first.unmount();

    economicApi.getEconomicThemeResearch.mockRejectedValue(new Error('down'));
    renderPage();
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready', 'catalog_error']));
  });

  it('follows a ranked theme from its row without opening it, keeps it on reload and counts the next publication', async () => {
    const rankedMemory = researchTheme({ id: MEMORY, rankings: { broad_confirmation: ranked(89, 1) } });
    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList(GEN_1, [rankedMemory]));
    const first = renderPage();
    const follow = await screen.findByRole('button', { name: 'Follow AI Memory in US' });
    expect(follow).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('button', { name: 'Following' })).toBeInTheDocument();

    fireEvent.click(follow);

    expect(follow).toHaveAttribute('aria-pressed', 'true');
    expect(economicApi.getEconomicThemeResearchDetail).not.toHaveBeenCalled();
    await waitFor(() => expect(sent().filter(({ event }) => event === 'follow_changed')).toEqual([
      expect.objectContaining({
        surface: 'overview', theme_id: MEMORY, generation_id: GEN_1, market: 'US', reason: 'followed',
      }),
    ]));
    first.unmount();

    economicApi.getEconomicThemeResearch.mockResolvedValue(researchList(GEN_2, [rankedMemory]));
    renderPage();

    expect(await screen.findByRole('button', { name: 'Following · 1 updated' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Follow AI Memory in US' })).toHaveAttribute('aria-pressed', 'true');
  });
});
