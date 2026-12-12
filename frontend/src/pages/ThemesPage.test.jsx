import { StrictMode } from 'react';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import ThemesPage from './ThemesPage';
import { postThemeEvents } from '../api/telemetry';
import { renderWithProviders } from '../test/renderWithProviders';

const economicApi = vi.hoisted(() => ({
  getEconomicThemes: vi.fn(),
  getEconomicTaxonomyReview: vi.fn(),
}));

const runtimeState = {
  runtimeReady: true,
  features: { social_signals: false },
};

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => runtimeState,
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

function renderPage() {
  return renderWithProviders(<ThemesPage />);
}

describe('ThemesPage', () => {
  beforeEach(() => {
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
    economicApi.getEconomicThemes.mockReset();
    economicApi.getEconomicThemes.mockRejectedValue(new Error('not configured'));
    economicApi.getEconomicTaxonomyReview.mockReset();
    economicApi.getEconomicTaxonomyReview.mockResolvedValue(null);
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

  it('uses the generation-scoped global view in economic authority mode', async () => {
    economicApi.getEconomicThemes.mockResolvedValue({
      generation_id: 'generation-1',
      generation: { authority_mode: 'economic' },
      themes: [{
        economic_theme_id: 'theme-1',
        display_name: 'AI Memory',
        lifecycle: 'active',
        definition: 'AI-driven memory demand.',
        metrics: {
          technical_attention: { availability: 'available', percentile: 92 },
          fundamental_attention: { availability: 'unavailable' },
          narrative_attention: { availability: 'available', percentile: 84 },
          emerging: { availability: 'available', percentile: 77 },
          broad_confirmation: { availability: 'available', percentile: 89 },
        },
      }],
    });
    economicApi.getEconomicTaxonomyReview.mockResolvedValue({
      generation_id: 'generation-1',
      allocations: [],
      reconciliation: [],
      operation_previews: [],
    });

    renderPage();

    expect(await screen.findByRole('heading', { name: 'Economic Themes' })).toBeInTheDocument();
    expect(screen.getByText('AI Memory')).toBeInTheDocument();
    expect(screen.getByText('Fundamental Attention')).toBeInTheDocument();
    expect(screen.getByText('Unavailable')).toBeInTheDocument();
    expect(screen.queryByText('Fundamental Momentum')).not.toBeInTheDocument();
    expect(screen.queryByTestId('taxonomy')).not.toBeInTheDocument();
  });

  it('keeps content-source management reachable in economic authority mode', async () => {
    // #471: ingested sources still feed economic evidence after cutover.
    economicApi.getEconomicThemes.mockResolvedValue({
      generation_id: 'generation-1',
      generation: { authority_mode: 'economic' },
      themes: [],
    });

    renderPage();

    fireEvent.click(await screen.findByRole('button', { name: 'Content sources' }));
    expect(screen.getByRole('heading', { name: 'Manage Content Sources' })).toBeInTheDocument();
  });

  it('switches to a newly published economic generation while mounted', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemes
      .mockResolvedValueOnce({
        generation_id: 'generation-legacy',
        generation: { authority_mode: 'dual' },
        themes: [],
      })
      .mockResolvedValueOnce({
        generation_id: 'generation-economic',
        generation: { authority_mode: 'economic' },
        themes: [{
          economic_theme_id: 'theme-1',
          display_name: 'AI Memory',
          lifecycle: 'active',
          definition: 'AI-driven memory demand.',
          metrics: {},
        }],
      });

    const { unmount } = renderPage();
    expect(await screen.findByTestId('taxonomy')).toBeInTheDocument();

    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });

    await waitFor(() => expect(economicApi.getEconomicThemes).toHaveBeenCalledTimes(2));
    expect(await screen.findByRole('heading', { name: 'Economic Themes' })).toBeInTheDocument();
    expect(screen.queryByTestId('taxonomy')).not.toBeInTheDocument();

    unmount();
    vi.useRealTimers();
  });

  it('refreshes an open economic-theme detail with the new generation', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemes
      .mockResolvedValueOnce({
        generation_id: 'generation-1',
        generation: { authority_mode: 'economic' },
        themes: [{
          economic_theme_id: 'theme-1',
          display_name: 'AI Memory',
          lifecycle: 'active',
          definition: 'Original definition.',
          metrics: {},
        }],
      })
      .mockResolvedValueOnce({
        generation_id: 'generation-2',
        generation: { authority_mode: 'economic' },
        themes: [{
          economic_theme_id: 'theme-1',
          display_name: 'AI Memory Infrastructure',
          lifecycle: 'established',
          definition: 'Updated definition.',
          metrics: {},
        }],
      });

    const { unmount } = renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    expect(screen.getByRole('dialog')).toHaveTextContent('Generation generation-1');
    expect(screen.getByRole('dialog')).toHaveTextContent('Original definition.');

    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });

    await waitFor(() => {
      expect(screen.getByRole('dialog')).toHaveTextContent(
        'AI Memory Infrastructure',
      );
    });
    expect(screen.getByRole('dialog')).toHaveTextContent('Generation generation-2');
    expect(screen.getByRole('dialog')).toHaveTextContent('Updated definition.');
    expect(screen.getByRole('dialog')).not.toHaveTextContent('Original definition.');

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
  const catalog = (generationId, symbols, authority = 'economic') => ({
    generation_id: generationId,
    generation: { authority_mode: authority },
    themes: [{
      economic_theme_id: MEMORY,
      display_name: 'AI Memory',
      lifecycle: 'active',
      definition: 'AI-driven memory demand.',
      metrics: {},
      constituents: symbols.map((symbol, index) => ({
        security_id: index + 1, canonical_symbol: symbol, market: 'US', exposure_kind: 'direct',
      })),
    }],
  });
  const sent = () => postThemeEvents.mock.calls.flatMap(([batch]) => batch);
  const sentNames = () => sent().map((event) => event.event);
  const selection = () => JSON.parse(sessionStorage.getItem('themeMeasurement.selection.v1'));
  let visibility;

  beforeEach(() => {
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
    economicApi.getEconomicThemes.mockReset();
    economicApi.getEconomicTaxonomyReview.mockReset();
    economicApi.getEconomicTaxonomyReview.mockResolvedValue(null);
  });

  it('enters once, opens a theme once per click and pins its generation', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemes
      .mockResolvedValueOnce(catalog(GEN_1, ['MU', '0700.HK']))
      .mockResolvedValue(catalog(GEN_2, ['NVDA']));

    const { unmount } = renderWithProviders(<StrictMode><ThemesPage /></StrictMode>);
    fireEvent.click(await screen.findByText('AI Memory'));
    await act(async () => {
      await vi.advanceTimersByTimeAsync(60_000);
    });
    await waitFor(() => expect(screen.getByRole('dialog')).toHaveTextContent(`Generation ${GEN_2}`));

    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready', 'theme_open']));
    expect(sent()[1]).toMatchObject({ generation_id: GEN_1, eligible_count: 1 });
    expect(sent()[2]).toMatchObject({ surface: 'overview', theme_id: MEMORY, generation_id: GEN_1 });
    expect(selection()).toMatchObject({
      themeId: MEMORY, generationId: GEN_1, members: ['MU', '0700.HK'],
    });
    unmount();
    vi.useRealTimers();
  });

  it('enters a hidden page only once it becomes visible', async () => {
    visibility = 'hidden';
    economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_1, ['MU']));

    renderPage();
    await screen.findByText('AI Memory');
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    expect(postThemeEvents).not.toHaveBeenCalled();

    visibility = 'visible';
    act(() => { document.dispatchEvent(new Event('visibilitychange')); });
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
  });

  it.each([
    ['legacy authority', () => economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_1, ['MU'], 'dual'))],
    ['measurement off', () => {
      runtimeState.capabilities.theme_measurement.enabled = false;
      economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_1, ['MU']));
    }],
    ['no measurement runtime', () => {
      runtimeState.capabilities = {};
      economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_1, ['MU']));
    }],
  ])('records and stores nothing under %s', async (_, arrange) => {
    arrange();
    renderPage();
    const card = await screen.findByText(/AI Memory|Theme Rankings|technical/, {}, { timeout: 5000 });
    if (card.textContent === 'AI Memory') fireEvent.click(card);
    await act(async () => { await new Promise((resolve) => { setTimeout(resolve, 20); }); });
    expect(postThemeEvents).not.toHaveBeenCalled();
    expect(selection()).toBeNull();
  });

  it('keeps the page usable while ingestion is down', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    postThemeEvents.mockRejectedValue(new Error('Network Error'));
    economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_1, ['MU']));

    const { unmount } = renderPage();
    fireEvent.click(await screen.findByText('AI Memory'));
    expect(screen.getByRole('dialog')).toHaveTextContent('AI Memory');
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());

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
    economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_1, ['MU']));
    const { unmount } = renderPage();
    await screen.findByText('AI Memory');
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));

    // The tab sits visible and idle past the session, then Beat publishes.
    await act(async () => { await vi.advanceTimersByTimeAsync(31 * 60_000); });
    economicApi.getEconomicThemes.mockResolvedValue(catalog(GEN_2, ['MU', 'NVDA']));
    await act(async () => { await vi.advanceTimersByTimeAsync(3 * 60_000); });

    expect(await economicApi.getEconomicThemes.mock.results.at(-1).value).toMatchObject({ generation_id: GEN_2 });
    expect(sentNames()).toEqual(['entry', 'catalog_ready']);
    unmount();
    vi.useRealTimers();
  });

  it('records the catalog once it recovers from a failed first load in a fresh tab', async () => {
    vi.useFakeTimers({ shouldAdvanceTime: true });
    economicApi.getEconomicThemes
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
    economicApi.getEconomicThemes.mockResolvedValueOnce(catalog(GEN_1, ['MU']));
    const first = renderPage();
    await screen.findByText('AI Memory');
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
    first.unmount();

    // A later mount whose catalog never loads, left idle past the session.
    economicApi.getEconomicThemes.mockRejectedValue(new Error('down'));
    const { unmount } = renderPage();
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready', 'catalog_error']));
    await act(async () => { await vi.advanceTimersByTimeAsync(31 * 60_000); });
    // A refetch with no data goes back to pending, so render that state apart.
    let fail;
    economicApi.getEconomicThemes.mockImplementation(
      () => new Promise((_resolve, reject) => { fail = reject; }),
    );
    await act(async () => { await vi.advanceTimersByTimeAsync(60_000); });
    await act(async () => { fail(new Error('down')); });
    await act(async () => { await vi.advanceTimersByTimeAsync(100); });

    expect(sentNames()).toEqual(['entry', 'catalog_ready', 'catalog_error']);
    unmount();
    vi.useRealTimers();
  });

  it('records a failed catalog load in a tab that saw economic authority', async () => {
    economicApi.getEconomicThemes.mockResolvedValueOnce(catalog(GEN_1, ['MU']));
    const first = renderPage();
    await screen.findByText('AI Memory');
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready']));
    first.unmount();

    economicApi.getEconomicThemes.mockRejectedValue(new Error('down'));
    renderPage();
    await waitFor(() => expect(sentNames()).toEqual(['entry', 'catalog_ready', 'catalog_error']));
  });
});
