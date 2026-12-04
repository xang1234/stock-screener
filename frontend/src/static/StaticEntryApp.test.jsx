import { render, screen } from '@testing-library/react';
import { afterEach, describe, expect, it, vi } from 'vitest';

vi.mock('./StaticAppShell', () => ({ default: () => <div>Static shell</div> }));

// The static entry must not load live-only modules: importing any of these fails the test.
const { liveOnly } = vi.hoisted(() => ({
  liveOnly: (name) => () => {
    throw new Error(`static entry imported live-only module ${name}`);
  },
}));
vi.mock('../App', liveOnly('App'));
vi.mock('../components/Layout/Layout', liveOnly('Layout'));
vi.mock('../contexts/RuntimeContext', liveOnly('RuntimeContext'));
vi.mock('../contexts/MarketContext', liveOnly('MarketContext'));
vi.mock('../contexts/PipelineContext', liveOnly('PipelineContext'));
vi.mock('../contexts/StrategyProfileContext', liveOnly('StrategyProfileContext'));
vi.mock('../pageLoaders', liveOnly('pageLoaders'));
vi.mock('../appQueryPersistence', liveOnly('appQueryPersistence'));
vi.mock('@tanstack/react-query-persist-client', liveOnly('react-query-persist-client'));
vi.mock('@tanstack/query-sync-storage-persister', liveOnly('query-sync-storage-persister'));
vi.mock('axios', liveOnly('axios'));

describe('StaticEntryApp', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
    document.head.querySelector('meta[name="theme-color"]')?.remove();
  });

  it('prefetches the manifest at load, syncs the color mode and renders the static shell', async () => {
    const fetchMock = vi.fn(async () => ({
      ok: true,
      status: 200,
      json: async () => ({ markets: {} }),
    }));
    vi.stubGlobal('fetch', fetchMock);
    const themeColor = document.createElement('meta');
    themeColor.name = 'theme-color';
    themeColor.content = 'placeholder';
    document.head.appendChild(themeColor);

    const { default: StaticEntryApp } = await import('./StaticEntryApp');

    // Requested at module load, before React mounts anything.
    expect(fetchMock).toHaveBeenCalledWith(
      expect.stringMatching(/static-data\/manifest\.json$/),
      expect.anything(),
    );

    render(<StaticEntryApp />);

    expect(await screen.findByText('Static shell')).toBeInTheDocument();
    expect(['light', 'dark']).toContain(document.documentElement.dataset.colorMode);
    expect(themeColor.content).not.toBe('placeholder');
  });
});
