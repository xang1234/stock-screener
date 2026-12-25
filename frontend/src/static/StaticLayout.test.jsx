import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { renderWithProviders } from '../test/renderWithProviders';
import { STATIC_MARKET_STORAGE_KEY, StaticMarketProvider } from './StaticMarketContext';
import StaticLayout from './StaticLayout';
import { SITE_TITLE } from './siteMeta';
import {
  STATIC_GENERATION_EXPIRED_EVENT,
  getStaticGeneration,
  staticBreadthQuery,
  staticGroupsQuery,
  staticScanManifestQuery,
} from './dataClient';
import { staticChartIndexQuery } from './chartClient';

const loaders = vi.hoisted(() => ({
  '/scan': vi.fn(() => Promise.resolve({})),
  '/breadth': vi.fn(() => Promise.resolve({})),
  '/groups': vi.fn(() => Promise.resolve({})),
}));

vi.mock('./staticPageLoaders', () => ({
  staticLoaderForPath: (path) => loaders[path] ?? null,
}));

const manifest = {
  default_market: 'US',
  generation: 'g1',
  data_root: 'g/g1/',
  supported_markets: ['US', 'HK'],
  unavailable_markets: ['IN'],
  markets: {
    US: { display_name: 'United States', features: {}, pages: {}, assets: {} },
    HK: { display_name: 'Hong Kong', features: {}, pages: {}, assets: {} },
  },
};

const refetch = vi.fn();
const manifestState = vi.hoisted(() => ({ loaded: true }));

vi.mock('./dataClient', async (importOriginal) => ({
  ...(await importOriginal()),
  useStaticManifest: () => ({ data: manifestState.loaded ? manifest : undefined, refetch, isFetching: false }),
}));

const renderLayout = (initialEntry = '/', options) => renderWithProviders(
  <MemoryRouter initialEntries={[initialEntry]}>
    <StaticMarketProvider
      supportedMarkets={manifest.supported_markets}
      unavailableMarkets={manifest.unavailable_markets}
      defaultMarket="US"
    >
      <StaticLayout><div data-testid="page">page</div></StaticLayout>
    </StaticMarketProvider>
  </MemoryRouter>,
  options,
);

describe('StaticLayout market selector', () => {
  afterEach(() => {
    window.localStorage.clear();
    refetch.mockClear();
  });

  it('lists unavailable markets as disabled options', () => {
    renderLayout();
    fireEvent.mouseDown(screen.getByRole('combobox', { name: 'Static market selector' }));
    const option = within(screen.getByRole('listbox')).getByRole('option', { name: /IN — unavailable/ });
    expect(option).toHaveAttribute('aria-disabled', 'true');
  });

  it('keeps an unavailable market from the URL selected and says so (#504)', () => {
    renderLayout('/?market=IN');

    expect(screen.getByRole('combobox', { name: 'Static market selector' })).toHaveTextContent('IN — unavailable');
    expect(screen.queryByTestId('page')).not.toBeInTheDocument();
    expect(screen.getByText(/IN data is not available in this publish/)).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(refetch).toHaveBeenCalled();
  });

  it('keeps an unavailable saved selection instead of switching markets', () => {
    window.localStorage.setItem(STATIC_MARKET_STORAGE_KEY, 'IN');
    renderLayout('/');

    expect(screen.getByRole('combobox', { name: 'Static market selector' })).toHaveTextContent('IN — unavailable');
    expect(screen.queryByTestId('page')).not.toBeInTheDocument();
  });

  it('offers a reload when the tab is left on a replaced data generation', async () => {
    renderLayout('/');
    expect(screen.queryByRole('button', { name: 'Reload' })).not.toBeInTheDocument();

    await act(async () => {
      window.dispatchEvent(new CustomEvent(STATIC_GENERATION_EXPIRED_EVENT, { detail: { dataRoot: 'g/g1/' } }));
    });

    expect(screen.getByText(/newer data has been published/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Reload' })).toBeInTheDocument();
    expect(screen.getByTestId('page')).toBeInTheDocument();
  });
});

describe('StaticLayout repo link and page title', () => {
  it('links the demo back to its GitHub repo in a new tab', () => {
    renderLayout();

    const link = screen.getByRole('link', { name: /Star on GitHub/ });
    expect(link).toHaveAttribute('href', 'https://github.com/xang1234/stock-screener');
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', expect.stringContaining('noopener'));
  });

  it('titles the tab with the page and market', () => {
    renderLayout('/breadth');

    expect(document.title).toBe('Breadth · US · Stock Scanner Daily');
  });

  it('names the Options page even when the market has no options nav item', () => {
    renderLayout('/options/AAPL');

    expect(screen.queryByRole('link', { name: 'Options' })).not.toBeInTheDocument();
    expect(document.title).toBe('Options · US · Stock Scanner Daily');
  });

  it('keeps the descriptive search title on the landing page', () => {
    renderLayout('/');

    expect(document.title).toBe(SITE_TITLE);
  });

  it('says the repo link opens a new tab', () => {
    renderLayout();

    expect(screen.getByRole('link', { name: 'Star on GitHub (opens in a new tab)' })).toBeInTheDocument();
  });
});

describe('StaticLayout publication status chip (#503)', () => {
  const setPublication = (publication) => {
    manifest.markets.US.publication = publication;
  };

  afterEach(() => {
    delete manifest.markets.US.publication;
    vi.useRealTimers();
  });

  it('shows a current market with its served session', () => {
    vi.useFakeTimers({ now: new Date('2026-10-10T12:00:00Z'), toFake: ['Date'] });
    setPublication({ state: 'current', session_date: '2026-10-09', late_after: '2026-10-13T20:00:00Z' });
    renderLayout();

    expect(screen.getByRole('status', { name: /^US data status/ })).toHaveTextContent('Current · 2026-10-09');
  });

  it('turns late on its own once the deadline passes with no new publish', () => {
    vi.useFakeTimers({ now: new Date('2026-10-13T20:00:01Z'), toFake: ['Date'] });
    setPublication({ state: 'current', session_date: '2026-10-09', late_after: '2026-10-13T20:00:00Z' });
    renderLayout();

    expect(screen.getByRole('status', { name: /^US data status/ })).toHaveTextContent('Late · 2026-10-09');
  });

  it('shows a market published behind its session as late', () => {
    setPublication({ state: 'stale', session_date: '2026-10-08', session_lag: 1, late_after: null });
    renderLayout();

    expect(screen.getByRole('status', { name: /^US data status/ })).toHaveTextContent('Late · 2026-10-08');
  });

  it('announces the status itself, not just the market', () => {
    setPublication({ state: 'stale', session_date: '2026-10-08', session_lag: 1, late_after: null });
    renderLayout();

    expect(screen.getByRole('status', { name: 'US data status: Late · 2026-10-08' })).toBeInTheDocument();
  });

  it('says unknown rather than current when a current publish has no deadline', () => {
    setPublication({ state: 'current', session_date: '2026-12-31', late_after: null });
    renderLayout();

    expect(screen.getByRole('status', { name: /^US data status/ })).toHaveTextContent('Status unknown');
  });

  it('says unknown rather than current when freshness cannot be decided', () => {
    setPublication({ state: 'unknown', session_date: null, late_after: null });
    renderLayout();

    expect(screen.getByRole('status', { name: /^US data status/ })).toHaveTextContent('Status unknown');
  });

  it('shows nothing for a manifest without a publication block', () => {
    renderLayout();

    expect(screen.queryByRole('status', { name: /^US data status/ })).not.toBeInTheDocument();
  });
});

describe('StaticLayout nav intent prefetch', () => {
  const PAGES = {
    scan: { path: 'us/scan/manifest.json' },
    breadth: { path: 'us/breadth.json' },
    groups: { path: 'us/groups.json', index_path: 'us/groups_index.json' },
  };
  const PAYLOADS = {
    'us/scan/manifest.json': { charts: { path: 'us/charts/index.json' } },
    'us/charts/index.json': { symbols: {} },
    'us/breadth.json': { rows: [] },
    'us/groups.json': { rows: [] },
    'us/groups_index.json': { rows: ['slim'] },
  };
  const fetchMock = vi.fn(async (url) => {
    const path = Object.keys(PAYLOADS).find((p) => String(url).endsWith(p));
    return path
      ? { ok: true, status: 200, json: async () => PAYLOADS[path] }
      : { ok: false, status: 500, json: async () => ({}) };
  });
  const generation = getStaticGeneration(manifest);

  beforeEach(() => {
    manifest.markets.US.pages = PAGES;
    vi.stubGlobal('fetch', fetchMock);
  });

  afterEach(() => {
    manifest.markets.US.pages = {};
    manifestState.loaded = true;
    vi.unstubAllGlobals();
    fetchMock.mockClear();
    Object.values(loaders).forEach((loader) => loader.mockClear());
  });

  it('loads the page code and its JSON into the key the page reads', async () => {
    const { queryClient } = renderLayout('/');

    fireEvent.mouseEnter(screen.getByRole('link', { name: 'Breadth' }));

    expect(loaders['/breadth']).toHaveBeenCalledOnce();
    const { queryKey } = staticBreadthQuery(PAGES.breadth.path, generation);
    await waitFor(() => expect(queryClient.getQueryData(queryKey)).toEqual(PAYLOADS['us/breadth.json']));
  });

  it('prefetches the slim Groups index, never the legacy groups.json', async () => {
    const { queryClient } = renderLayout('/');

    fireEvent.mouseEnter(screen.getByRole('link', { name: 'Groups' }));

    const { queryKey } = staticGroupsQuery(PAGES.groups.index_path, generation);
    await waitFor(() => expect(queryClient.getQueryData(queryKey)).toEqual({ rows: ['slim'] }));
    expect(fetchMock.mock.calls.map(([url]) => String(url)).some((url) => url.endsWith('/groups.json'))).toBe(false);
  });

  it('follows the scan manifest to its chart index on focus', async () => {
    const { queryClient } = renderLayout('/');

    fireEvent.focus(screen.getByRole('link', { name: 'Scan' }));

    expect(loaders['/scan']).toHaveBeenCalledOnce();
    const chartKey = staticChartIndexQuery('us/charts/index.json', generation).queryKey;
    await waitFor(() => expect(queryClient.getQueryData(chartKey)).toEqual({ symbols: {}, generation: 'g1' }));
    expect(queryClient.getQueryData(staticScanManifestQuery(PAGES.scan.path, generation).queryKey))
      .toEqual(PAYLOADS['us/scan/manifest.json']);
  });

  it('loads only the page code before the manifest has loaded', async () => {
    manifestState.loaded = false;
    renderLayout('/');

    fireEvent.mouseEnter(screen.getByRole('link', { name: 'Groups' }));
    fireEvent.touchStart(screen.getByRole('link', { name: 'Scan' }));

    expect(loaders['/groups']).toHaveBeenCalledOnce();
    expect(loaders['/scan']).toHaveBeenCalledOnce();
    await act(async () => {});
    expect(fetchMock).not.toHaveBeenCalled();
  });
});

describe('StaticLayout on a phone-width screen', () => {
  beforeEach(() => {
    // useMediaQuery(breakpoints.down('md')) matches.
    window.matchMedia = vi.fn().mockReturnValue({
      matches: true,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
    });
  });

  afterEach(() => {
    delete window.matchMedia;
    window.localStorage.clear();
  });

  it('keeps the read-only cue and a compact market picker', () => {
    renderLayout();

    expect(screen.getByRole('img', { name: 'Read-only' })).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Static market selector' })).toHaveTextContent(/^🇺🇸 US$/);

    const nav = screen.getByRole('navigation', { name: 'Main' });
    fireEvent.click(within(nav).getByRole('button', { name: 'More' }));
    expect(within(screen.getByRole('list', { name: 'More' })).getByText('Read-only')).toBeInTheDocument();
  });

  it('offers the GitHub repo from the More menu', () => {
    renderLayout();

    fireEvent.click(within(screen.getByRole('navigation', { name: 'Main' })).getByRole('button', { name: 'More' }));
    expect(within(screen.getByRole('list', { name: 'More' })).getByRole('link', { name: /Star on GitHub/ }))
      .toHaveAttribute('href', 'https://github.com/xang1234/stock-screener');
  });
});
