import { createTheme, ThemeProvider } from '@mui/material';
import { fireEvent, render, screen } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import MarketScanPage from './MarketScanPage';

const runtimeState = {
  features: {
    themes: false,
    social_signals: false,
  },
};
const keyMarketsRenderSpy = vi.hoisted(() => vi.fn());
const cotRenderSpy = vi.hoisted(() => vi.fn());

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => runtimeState,
}));

vi.mock('../components/MarketScan/KeyMarketsTab', () => ({
  default: () => {
    keyMarketsRenderSpy();
    return <div>key-markets</div>;
  },
}));

vi.mock('../components/MarketScan/DailyMarketSnapshotTab', () => ({
  default: ({ showSocialSignals, onOpenSocialSignals }) => <div>
    daily-snapshot-tab
    {showSocialSignals ? <button type="button" onClick={onOpenSocialSignals}>daily-social-card</button> : null}
  </div>,
}));

vi.mock('../components/MarketScan/ThemesTab', () => ({
  default: () => <div>themes-tab</div>,
}));

vi.mock('../components/MarketScan/WatchlistsTab', () => ({
  default: () => <div>watchlists-tab</div>,
}));

vi.mock('../components/MarketScan/EarningsCalendarTab', () => ({
  default: () => <div>earnings-calendar-tab</div>,
}));

vi.mock('../components/MarketScan/StockbeeMmTab', () => ({
  default: () => <div>stockbee-tab</div>,
}));

vi.mock('../features/socialSignals/SocialSignalsTab', () => ({
  default: () => <div>social-signals-tab</div>,
}));

vi.mock('../features/cot/CotPositioningTab', () => ({
  default: () => {
    cotRenderSpy();
    return <div>cot-positioning-tab</div>;
  },
}));

describe('MarketScanPage capability gating', () => {
  beforeEach(() => {
    keyMarketsRenderSpy.mockClear();
    cotRenderSpy.mockClear();
    runtimeState.features = { themes: false, social_signals: false };
  });

  it('places COT after Key Markets and before Themes without eager mounting', async () => {
    runtimeState.features = { themes: true, social_signals: false };
    render(
      <ThemeProvider theme={createTheme()}>
        <MarketScanPage />
      </ThemeProvider>
    );

    expect(screen.getAllByRole('tab').map((tab) => tab.textContent)).toEqual([
      'Daily Snapshot', 'Key Markets', 'COT Positioning', 'Themes', 'Watchlists', 'Earnings', 'Stockbee MM',
    ]);
    expect(cotRenderSpy).not.toHaveBeenCalled();
    fireEvent.click(screen.getByRole('tab', { name: 'COT Positioning' }));
    expect(await screen.findByText('cot-positioning-tab')).toBeInTheDocument();
    expect(cotRenderSpy).toHaveBeenCalledTimes(1);
  });

  it('shows Social Signals directly after Daily only when enabled', async () => {
    runtimeState.features = { themes: false, social_signals: true };
    render(
      <ThemeProvider theme={createTheme()}>
        <MarketScanPage />
      </ThemeProvider>
    );

    const tabs = screen.getAllByRole('tab').map((tab) => tab.textContent);
    expect(tabs.slice(0, 3)).toEqual(['Daily Snapshot', 'Social Signals', 'Key Markets']);
    fireEvent.click(screen.getByRole('button', { name: 'daily-social-card' }));
    expect(await screen.findByText('social-signals-tab')).toBeInTheDocument();
  });

  it('removes the Themes tab when themes are disabled', () => {
    render(
      <ThemeProvider theme={createTheme()}>
        <MarketScanPage />
      </ThemeProvider>
    );

    expect(screen.queryByRole('tab', { name: 'Themes' })).not.toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Key Markets' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Daily Snapshot' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Watchlists' })).toBeInTheDocument();
    expect(screen.getByRole('tab', { name: 'Stockbee MM' })).toBeInTheDocument();
  });

  it('does not mount the Key Markets tab until the user selects it', async () => {
    render(
      <ThemeProvider theme={createTheme()}>
        <MarketScanPage />
      </ThemeProvider>
    );

    expect(screen.getByText('daily-snapshot-tab')).toBeInTheDocument();
    expect(screen.queryByText('key-markets')).not.toBeInTheDocument();
    expect(keyMarketsRenderSpy).not.toHaveBeenCalled();

    fireEvent.click(screen.getByRole('tab', { name: 'Key Markets' }));

    expect(await screen.findByText('key-markets')).toBeInTheDocument();
    expect(keyMarketsRenderSpy).toHaveBeenCalled();
  });

  it('opens the earnings calendar as a Daily sub-tab', async () => {
    render(
      <ThemeProvider theme={createTheme()}>
        <MarketScanPage />
      </ThemeProvider>
    );

    expect(screen.queryByText('earnings-calendar-tab')).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('tab', { name: 'Earnings' }));
    expect(await screen.findByText('earnings-calendar-tab')).toBeInTheDocument();
  });
});
