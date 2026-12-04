import { lazy, Suspense } from 'react';
import { HashRouter as Router, Navigate, Route, Routes } from 'react-router-dom';
import StaticLayout from './StaticLayout';
import { PageSkeleton } from '../components/common/LoadingSkeletons';
import StaticHomePage from './pages/StaticHomePage';
import { StaticMarketProvider } from './StaticMarketContext';
import {
  getStaticSupportedMarkets,
  getStaticUnavailableMarkets,
  useStaticManifest,
} from './dataClient';

import {
  loadStaticBreadthPage,
  loadStaticGroupsPage,
  loadStaticOptionsPage,
  loadStaticOptionsSymbolPage,
  loadStaticScanPage,
  loadStaticScoreboardPage,
} from './staticPageLoaders';

// Only the landing page ships with the shell; the rest load on navigation
// (or earlier, when the nav prefetches them on hover).
const StaticScanPage = lazy(loadStaticScanPage);
const StaticBreadthPage = lazy(loadStaticBreadthPage);
const StaticGroupsPage = lazy(loadStaticGroupsPage);
const StaticOptionsPage = lazy(loadStaticOptionsPage);
const StaticOptionsSymbolPage = lazy(loadStaticOptionsSymbolPage);
const StaticScoreboardPage = lazy(loadStaticScoreboardPage);

function StaticAppContent() {
  const manifestQuery = useStaticManifest();
  const supportedMarkets = getStaticSupportedMarkets(manifestQuery.data);
  const defaultMarket = manifestQuery.data?.default_market || supportedMarkets[0] || 'US';

  return (
    <StaticMarketProvider
      supportedMarkets={supportedMarkets}
      unavailableMarkets={getStaticUnavailableMarkets(manifestQuery.data)}
      defaultMarket={defaultMarket}
    >
      <StaticLayout>
        {/* Lazy pages load inside the layout, keeping the app bar. */}
        <Suspense fallback={<PageSkeleton />}>
          <Routes>
            <Route path="/" element={<StaticHomePage />} />
            <Route path="/scan" element={<StaticScanPage />} />
            <Route path="/breadth" element={<StaticBreadthPage />} />
            <Route path="/groups" element={<StaticGroupsPage />} />
            <Route path="/options" element={<StaticOptionsPage />} />
            <Route path="/options/:symbol" element={<StaticOptionsSymbolPage />} />
            <Route path="/scoreboard" element={<StaticScoreboardPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </StaticLayout>
    </StaticMarketProvider>
  );
}

function StaticAppShell() {
  return (
    <Router>
      <StaticAppContent />
    </Router>
  );
}

export default StaticAppShell;
