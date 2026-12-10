import { QueryClient, QueryClientProvider, dehydrate } from '@tanstack/react-query';
import { PersistQueryClientProvider } from '@tanstack/react-query-persist-client';
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import {
  DEFAULT_CAPABILITIES,
  RuntimeProvider,
  mergeBootstrapCapabilities,
  useRuntime,
} from './RuntimeContext';
import { shouldDehydratePersistedQuery } from '../appQueryPersistence';
import { getBreadthBootstrap } from '../api/breadth';
import BreadthPage from '../pages/BreadthPage';

const {
  getAppCapabilities,
  loginServer,
  logoutServer,
  startRuntimeBootstrap,
  setUnauthorizedResponseHandler,
  updateRuntimeMarkets,
} = vi.hoisted(() => ({
  getAppCapabilities: vi.fn(),
  loginServer: vi.fn(),
  logoutServer: vi.fn(),
  startRuntimeBootstrap: vi.fn(),
  setUnauthorizedResponseHandler: vi.fn(),
  updateRuntimeMarkets: vi.fn(),
}));

vi.mock('../api/client', () => ({
  setUnauthorizedResponseHandler,
}));

vi.mock('../api/appRuntime', () => ({
  getAppCapabilities: (...args) => getAppCapabilities(...args),
  startRuntimeBootstrap: (...args) => startRuntimeBootstrap(...args),
  updateRuntimeMarkets: (...args) => updateRuntimeMarkets(...args),
}));

vi.mock('../api/auth', () => ({
  loginServer: (...args) => loginServer(...args),
  logoutServer: (...args) => logoutServer(...args),
}));

vi.mock('../api/breadth', () => ({
  getBreadthBootstrap: vi.fn().mockRejectedValue(new Error('no snapshot')),
  getBreadthContributorIndex: vi.fn().mockResolvedValue({ dates: [] }),
  getBreadthContributors: vi.fn(),
  getCurrentBreadth: vi.fn().mockResolvedValue(null),
  getHistoricalBreadth: vi.fn().mockResolvedValue([]),
}));

vi.mock('../api/stocks', () => ({
  getPriceHistory: vi.fn().mockResolvedValue([]),
}));

vi.mock('../components/Charts/BreadthChart', () => ({
  default: () => null,
}));

function RuntimeProbe() {
  const {
    auth,
    runtimeReady,
    bootstrapRequired,
    bootstrapState,
    primaryMarket,
    enabledMarkets,
    marketCatalog,
    supportedMarkets,
    deploymentMarkets,
    startBootstrap,
  } = useRuntime();

  return (
    <>
      <div data-testid="runtime-ready">{String(runtimeReady)}</div>
      <div data-testid="auth-required">{String(auth.required)}</div>
      <div data-testid="auth-authenticated">{String(auth.authenticated)}</div>
      <div data-testid="bootstrap-required">{String(bootstrapRequired)}</div>
      <div data-testid="bootstrap-state">{bootstrapState}</div>
      <div data-testid="primary-market">{primaryMarket}</div>
      <div data-testid="enabled-markets">{enabledMarkets.join(',')}</div>
      <div data-testid="market-catalog-labels">
        {marketCatalog.markets.map((market) => market.label).join(',')}
      </div>
      <div data-testid="supported-markets">{supportedMarkets.join(',')}</div>
      <div data-testid="deployment-markets">{deploymentMarkets.join(',')}</div>
      <button
        type="button"
        onClick={() => startBootstrap({ primaryMarket: 'HK', enabledMarkets: ['HK', 'US'] })}
      >
        Start bootstrap
      </button>
    </>
  );
}

function createTestQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        retryDelay: 1,
        gcTime: Infinity,
      },
    },
  });
}

function renderRuntime(queryClient = createTestQueryClient()) {
  const rendered = render(
    <QueryClientProvider client={queryClient}>
      <RuntimeProvider>
        <RuntimeProbe />
      </RuntimeProvider>
    </QueryClientProvider>
  );

  return {
    queryClient,
    ...rendered,
  };
}

// Mirrors a page refresh: the previous page load persisted its cache under the
// app's persistence policy, and this one restores it while the live
// capabilities request is still in flight.
function renderRestoredRuntime(cachedCapabilities, { updatedAt = Date.now() - 60_000 } = {}) {
  const previousPageClient = createTestQueryClient();
  previousPageClient.setQueryData(['appCapabilities'], cachedCapabilities, { updatedAt });
  const persistedClient = {
    timestamp: Date.now(),
    buster: '',
    clientState: dehydrate(previousPageClient, {
      shouldDehydrateQuery: shouldDehydratePersistedQuery,
    }),
  };
  const persister = {
    persistClient: async () => {},
    restoreClient: async () => persistedClient,
    removeClient: async () => {},
  };
  const queryClient = createTestQueryClient();

  render(
    <PersistQueryClientProvider client={queryClient} persistOptions={{ persister }}>
      <RuntimeProvider>
        <RuntimeProbe />
      </RuntimeProvider>
    </PersistQueryClientProvider>
  );

  return queryClient;
}

function deferLiveCapabilities() {
  let resolve;
  getAppCapabilities.mockReturnValue(new Promise((res) => { resolve = res; }));
  return (capabilities) => resolve(capabilities);
}

const capabilitiesWith = (overrides) => ({
  ...DEFAULT_CAPABILITIES,
  ...overrides,
  auth: { ...DEFAULT_CAPABILITIES.auth, ...overrides.auth },
});

describe('RuntimeProvider', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    getAppCapabilities.mockReset();
    loginServer.mockReset();
    logoutServer.mockReset();
    startRuntimeBootstrap.mockReset();
    setUnauthorizedResponseHandler.mockReset();
    updateRuntimeMarkets.mockReset();
  });

  it('marks runtime ready after app capabilities errors out', async () => {
    getAppCapabilities.mockRejectedValue(new Error('backend unavailable'));

    renderRuntime();

    expect(screen.getByTestId('runtime-ready')).toHaveTextContent('false');

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });

    expect(screen.getByTestId('auth-required')).toHaveTextContent('false');
    expect(getAppCapabilities).toHaveBeenCalledTimes(2);
  });

  it('lets a page request its bootstrap snapshot after app capabilities errors out', async () => {
    getAppCapabilities.mockRejectedValue(new Error('backend unavailable'));
    function ReadyPage() {
      return useRuntime().runtimeReady ? <BreadthPage /> : null;
    }

    render(
      <QueryClientProvider client={createTestQueryClient()}>
        <RuntimeProvider>
          <ReadyPage />
        </RuntimeProvider>
      </QueryClientProvider>
    );

    await waitFor(() => expect(getBreadthBootstrap).toHaveBeenCalledWith('US'));
  });

  it('refetches app capabilities on mount even when cached auth state is fresh', async () => {
    const queryClient = createTestQueryClient();
    queryClient.setQueryData(['appCapabilities'], {
      ...DEFAULT_CAPABILITIES,
      auth: {
        ...DEFAULT_CAPABILITIES.auth,
        required: true,
        authenticated: false,
      },
    });
    getAppCapabilities.mockResolvedValue({
      ...DEFAULT_CAPABILITIES,
      auth: {
        ...DEFAULT_CAPABILITIES.auth,
        required: true,
        authenticated: true,
      },
    });

    renderRuntime(queryClient);

    expect(screen.getByTestId('auth-required')).toHaveTextContent('true');

    await waitFor(() => {
      expect(queryClient.getQueryData(['appCapabilities'])?.auth.authenticated).toBe(true);
    });
    expect(getAppCapabilities).toHaveBeenCalledTimes(1);
  });

  it('renders from restored capabilities of an authenticated session before the live check returns', async () => {
    deferLiveCapabilities();

    renderRestoredRuntime(capabilitiesWith({ auth: { required: true, authenticated: true } }));

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('auth-required')).toHaveTextContent('true');
    expect(screen.getByTestId('auth-authenticated')).toHaveTextContent('true');
    expect(getAppCapabilities).toHaveBeenCalledTimes(1);
  });

  it('renders from restored capabilities of a server without auth before the live check returns', async () => {
    deferLiveCapabilities();

    renderRestoredRuntime(capabilitiesWith({
      auth: { required: false, authenticated: false },
      primary_market: 'HK',
    }));

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('primary-market')).toHaveTextContent('HK');
    expect(getAppCapabilities).toHaveBeenCalledTimes(1);
  });

  it('waits for the live check when restored capabilities say the session was logged out', async () => {
    const resolveLive = deferLiveCapabilities();

    renderRestoredRuntime(capabilitiesWith({ auth: { required: true, authenticated: false } }));

    await waitFor(() => expect(getAppCapabilities).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId('auth-required')).toHaveTextContent('true');
    expect(screen.getByTestId('runtime-ready')).toHaveTextContent('false');

    resolveLive(capabilitiesWith({ auth: { required: true, authenticated: false } }));

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('auth-authenticated')).toHaveTextContent('false');
  });

  it('waits for the live check when restored capabilities still require bootstrap', async () => {
    const resolveLive = deferLiveCapabilities();

    renderRestoredRuntime(capabilitiesWith({ bootstrap_required: true }));

    await waitFor(() => expect(getAppCapabilities).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId('bootstrap-required')).toHaveTextContent('true');
    expect(screen.getByTestId('runtime-ready')).toHaveTextContent('false');

    resolveLive(capabilitiesWith({ bootstrap_required: false }));

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('bootstrap-required')).toHaveTextContent('false');
  });

  it('switches to the live logged-out state when the restored session has expired', async () => {
    const resolveLive = deferLiveCapabilities();

    renderRestoredRuntime(capabilitiesWith({ auth: { required: true, authenticated: true } }));

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('auth-authenticated')).toHaveTextContent('true');

    resolveLive(capabilitiesWith({ auth: { required: true, authenticated: false } }));

    await waitFor(() => {
      expect(screen.getByTestId('auth-authenticated')).toHaveTextContent('false');
    });
    expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
  });

  it('waits for the live check when a restored logged-out entry is dated ahead of this clock', async () => {
    const resolveLive = deferLiveCapabilities();

    renderRestoredRuntime(
      capabilitiesWith({ auth: { required: true, authenticated: false } }),
      { updatedAt: Date.now() + 60_000 },
    );

    await waitFor(() => expect(getAppCapabilities).toHaveBeenCalledTimes(1));
    expect(screen.getByTestId('auth-required')).toHaveTextContent('true');
    expect(screen.getByTestId('runtime-ready')).toHaveTextContent('false');

    resolveLive(capabilitiesWith({ auth: { required: true, authenticated: false } }));

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
  });

  it('joins the live check in flight when page requests come back unauthorized', async () => {
    const resolveLive = deferLiveCapabilities();

    renderRestoredRuntime(capabilitiesWith({ auth: { required: true, authenticated: true } }));

    await waitFor(() => expect(getAppCapabilities).toHaveBeenCalledTimes(1));
    const handleUnauthorized = setUnauthorizedResponseHandler.mock.calls.at(-1)[0];
    await act(async () => {
      handleUnauthorized();
      handleUnauthorized();
      handleUnauthorized();
    });
    expect(getAppCapabilities).toHaveBeenCalledTimes(1);

    resolveLive(capabilitiesWith({ auth: { required: true, authenticated: false } }));

    await waitFor(() => {
      expect(screen.getByTestId('auth-authenticated')).toHaveTextContent('false');
    });
    expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
  });

  it('exposes bootstrap metadata from app capabilities', async () => {
    getAppCapabilities.mockResolvedValue({
      features: { themes: true, chatbot: true, tasks: true },
      auth: { required: false, configured: true, authenticated: true, mode: 'session_cookie', message: null },
      scan_defaults: { universe: 'all', screeners: ['minervini'], composite_method: 'weighted_average', criteria: {} },
      bootstrap_required: true,
      primary_market: 'HK',
      enabled_markets: ['HK', 'US'],
      market_catalog: {
        version: 'test.v1',
        markets: [
          {
            code: 'US',
            label: 'United States',
            currency: 'USD',
            timezone: 'America/New_York',
            calendar_id: 'XNYS',
            exchanges: ['NYSE', 'NASDAQ'],
            indexes: ['SP500'],
            capabilities: {},
          },
          {
            code: 'HK',
            label: 'Hong Kong',
            currency: 'HKD',
            timezone: 'Asia/Hong_Kong',
            calendar_id: 'XHKG',
            exchanges: ['HKEX'],
            indexes: ['HSI'],
            capabilities: {},
          },
        ],
      },
      bootstrap_state: 'running',
      supported_markets: ['US', 'HK', 'IN', 'JP', 'KR', 'TW', 'CN', 'CA', 'DE', 'SG', 'AU', 'MY'],
      deployment_markets: ['US', 'HK'],
      api_base_path: '/api',
    });

    renderRuntime();

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });

    expect(screen.getByTestId('bootstrap-required')).toHaveTextContent('true');
    expect(screen.getByTestId('primary-market')).toHaveTextContent('HK');
    expect(screen.getByTestId('enabled-markets')).toHaveTextContent('HK,US');
    expect(screen.getByTestId('market-catalog-labels')).toHaveTextContent('United States,Hong Kong');
    expect(screen.getByTestId('deployment-markets')).toHaveTextContent(/^US,HK$/);
  });

  it('treats every supported market as deployable when an older backend omits deployment markets', async () => {
    getAppCapabilities.mockResolvedValue({
      ...DEFAULT_CAPABILITIES,
      supported_markets: ['US', 'HK', 'JP'],
    });

    renderRuntime();

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('deployment-markets')).toHaveTextContent(/^US,HK,JP$/);
  });

  it('updates cached bootstrap state immediately after bootstrap starts', async () => {
    getAppCapabilities
      .mockResolvedValueOnce({
        ...DEFAULT_CAPABILITIES,
        bootstrap_required: true,
        bootstrap_state: 'not_started',
      })
      .mockImplementationOnce(() => new Promise(() => {}));
    startRuntimeBootstrap.mockResolvedValue({
      bootstrap_required: true,
      empty_system: true,
      primary_market: 'HK',
      enabled_markets: ['HK', 'US'],
      bootstrap_state: 'running',
      supported_markets: ['US', 'HK', 'IN', 'JP', 'KR', 'TW', 'CN', 'CA', 'DE', 'SG', 'AU', 'MY'],
      bootstrap_stages: [
        { key: 'seed', label: 'Seed Import' },
        { key: 'scan', label: 'First Scan' },
      ],
      task_id: 'task-bootstrap-123',
    });

    const { queryClient } = renderRuntime();

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });
    expect(screen.getByTestId('bootstrap-state')).toHaveTextContent('not_started');

    fireEvent.click(screen.getByRole('button', { name: 'Start bootstrap' }));

    await waitFor(() => {
      expect(startRuntimeBootstrap).toHaveBeenCalledWith({
        primaryMarket: 'HK',
        enabledMarkets: ['HK', 'US'],
      });
    });
    await waitFor(() => {
      expect(screen.getByTestId('bootstrap-required')).toHaveTextContent('true');
      expect(screen.getByTestId('bootstrap-state')).toHaveTextContent('running');
      expect(screen.getByTestId('primary-market')).toHaveTextContent('HK');
      expect(screen.getByTestId('enabled-markets')).toHaveTextContent('HK,US');
    });

    await waitFor(() => {
      expect(queryClient.getQueryData(['runtimeActivity'])?.bootstrap.stages).toEqual([
        { key: 'seed', label: 'Seed Import' },
        { key: 'scan', label: 'First Scan' },
      ]);
      expect(queryClient.getQueryData(['runtimeActivity'])?.markets).toEqual([
        expect.objectContaining({
          market: 'HK',
          stage_key: 'seed',
          stage_label: 'Seed Import',
          task_id: 'task-bootstrap-123',
        }),
        expect.objectContaining({
          market: 'US',
          stage_key: 'seed',
          stage_label: 'Seed Import',
          task_id: null,
        }),
      ]);
      expect(queryClient.getQueryData(['appCapabilities'])?.market_catalog).toEqual(
        DEFAULT_CAPABILITIES.market_catalog
      );
    });
  });

  it('preserves the non-US markets in bootstrap fallback supported markets', async () => {
    getAppCapabilities
      .mockResolvedValueOnce({
        ...DEFAULT_CAPABILITIES,
        bootstrap_required: true,
        bootstrap_state: 'not_started',
      })
      .mockImplementationOnce(() => new Promise(() => {}));
    startRuntimeBootstrap.mockResolvedValue({
      bootstrap_required: true,
      empty_system: true,
      primary_market: 'HK',
      enabled_markets: ['HK', 'US'],
      bootstrap_state: 'running',
      supported_markets: null,
      task_id: 'task-bootstrap-123',
    });

    const { queryClient } = renderRuntime();

    await waitFor(() => {
      expect(screen.getByTestId('runtime-ready')).toHaveTextContent('true');
    });

    queryClient.setQueryData(['appCapabilities'], (previous) => ({
      ...(previous ?? DEFAULT_CAPABILITIES),
      supported_markets: null,
    }));

    fireEvent.click(screen.getByRole('button', { name: 'Start bootstrap' }));

    await waitFor(() => {
      expect(startRuntimeBootstrap).toHaveBeenCalledTimes(1);
      expect(queryClient.getQueryData(['appCapabilities'])?.supported_markets).toEqual(
        DEFAULT_CAPABILITIES.supported_markets
      );
      expect(screen.getByTestId('supported-markets')).toHaveTextContent('US,HK,IN,JP,KR,TW,CN,CA,DE,SG,AU,MY');
    });
  });
});

describe('fallback capabilities', () => {
  it('keeps options analytics disabled until the backend opts in', () => {
    expect(DEFAULT_CAPABILITIES.features.options_analytics).toBe(false);
  });

  it('keeps social signals disabled until the backend opts in', () => {
    expect(DEFAULT_CAPABILITIES.features.social_signals).toBe(false);
  });
});

describe('mergeBootstrapCapabilities', () => {
  it('falls back to the default supported markets when bootstrap omits them', () => {
    const merged = mergeBootstrapCapabilities(null, {
      bootstrap_required: true,
      primary_market: 'HK',
      enabled_markets: ['HK', 'US'],
      bootstrap_state: 'running',
      supported_markets: null,
    });

    expect(merged.supported_markets).toEqual(DEFAULT_CAPABILITIES.supported_markets);
  });

  it('takes deployment markets from the bootstrap response, else keeps the known ones', () => {
    const previous = { ...DEFAULT_CAPABILITIES, deployment_markets: ['US', 'HK'] };
    const data = { bootstrap_required: true, primary_market: 'HK', enabled_markets: ['HK'], bootstrap_state: 'running' };

    expect(mergeBootstrapCapabilities(previous, { ...data, deployment_markets: ['HK'] }).deployment_markets)
      .toEqual(['HK']);
    expect(mergeBootstrapCapabilities(previous, data).deployment_markets).toEqual(['US', 'HK']);
  });
});
