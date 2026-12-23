/**
 * Market Scan page with vertical side tabs for different scan views.
 */
import { lazy, Suspense, useEffect, useMemo, useState } from 'react';
import { Box, CircularProgress, Tabs, Tab, Paper } from '@mui/material';
import DailyMarketSnapshotTab from '../components/MarketScan/DailyMarketSnapshotTab';
import { useRuntime } from '../contexts/RuntimeContext';
import { mobileNavOffset } from '../components/Layout/shellNav';

const KeyMarketsTab = lazy(() => import('../components/MarketScan/KeyMarketsTab'));
const CotPositioningTab = lazy(() => import('../features/cot/CotPositioningTab'));
const ThemesTab = lazy(() => import('../components/MarketScan/ThemesTab'));
const WatchlistsTab = lazy(() => import('../components/MarketScan/WatchlistsTab'));
const EarningsCalendarTab = lazy(() => import('../components/MarketScan/EarningsCalendarTab'));
const StockbeeMmTab = lazy(() => import('../components/MarketScan/StockbeeMmTab'));
const SocialSignalsTab = lazy(() => import('../features/socialSignals/SocialSignalsTab'));

function LazyTabFallback() {
  return (
    <Box display="flex" justifyContent="center" alignItems="center" height="100%">
      <CircularProgress size={24} />
    </Box>
  );
}

function renderLazyTab(TabComponent) {
  return (
    <Suspense fallback={<LazyTabFallback />}>
      <TabComponent />
    </Suspense>
  );
}

function MarketScanPage() {
  const { features } = useRuntime();
  const [selectedTab, setSelectedTab] = useState(0);
  // Daily Snapshot first: it renders from one cached payload, while Key
  // Markets mounts the TradingView widget (~180 external requests) — only
  // pay that cost when the user opens that tab.
  const subTabs = useMemo(() => ([
    { id: 'daily_snapshot', label: 'Daily Snapshot', render: () => (
      <DailyMarketSnapshotTab showSocialSignals={features.social_signals}
        onOpenSocialSignals={() => setSelectedTab(1)} />
    ) },
    ...(features.social_signals
      ? [{ id: 'social_signals', label: 'Social Signals', render: () => renderLazyTab(SocialSignalsTab) }]
      : []),
    { id: 'key_markets', label: 'Key Markets', render: () => renderLazyTab(KeyMarketsTab) },
    { id: 'cot_positioning', label: 'COT Positioning', render: () => renderLazyTab(CotPositioningTab) },
    ...(features.themes
      ? [{ id: 'themes', label: 'Themes', render: () => renderLazyTab(ThemesTab) }]
      : []),
    { id: 'watchlists', label: 'Watchlists', render: () => renderLazyTab(WatchlistsTab) },
    { id: 'earnings', label: 'Earnings', render: () => renderLazyTab(EarningsCalendarTab) },
    { id: 'stockbee_mm', label: 'Stockbee MM', render: () => renderLazyTab(StockbeeMmTab) },
  ]), [features.social_signals, features.themes]);

  useEffect(() => {
    if (selectedTab >= subTabs.length) {
      setSelectedTab(0);
    }
  }, [selectedTab, subTabs.length]);

  return (
    <Box
      sx={{
        display: 'flex',
        // Phones also lose the bottom nav bar's height (Layout pads the page for it).
        height: { xs: `calc(100dvh - 70px - ${mobileNavOffset(8)})`, md: 'calc(100vh - 70px)' },
      }}
    >
      {/* Left sidebar with vertical tabs */}
      <Paper
        elevation={1}
        sx={{
          width: 120,
          flexShrink: 0,
          borderRight: 1,
          borderColor: 'divider',
        }}
      >
        <Tabs
          orientation="vertical"
          value={selectedTab}
          onChange={(e, v) => setSelectedTab(v)}
          sx={{
            '& .MuiTab-root': {
              alignItems: 'flex-start',
              textAlign: 'left',
              minHeight: 36,
              px: 1.5,
              fontSize: '12px',
            },
          }}
        >
          {subTabs.map((tab) => (
            <Tab
              key={tab.id}
              label={tab.label}
            />
          ))}
        </Tabs>
      </Paper>

      {/* Main content area */}
      <Box sx={{ flex: 1, overflow: 'hidden', p: 1 }}>
        {subTabs[selectedTab]?.render()}
      </Box>
    </Box>
  );
}

export default MarketScanPage;
