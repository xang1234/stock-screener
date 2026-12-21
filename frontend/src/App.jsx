import { lazy, Suspense } from 'react';
import { QueryClientProvider } from '@tanstack/react-query';
import { PersistQueryClientProvider, removeOldestQuery } from '@tanstack/react-query-persist-client';
import { createSyncStoragePersister } from '@tanstack/query-sync-storage-persister';
import { BrowserRouter as Router, Routes, Route, Navigate } from 'react-router-dom';
import {
  AppBar,
  Box,
  Container,
  Toolbar,
} from '@mui/material';

import { STATIC_SITE_MODE } from './config/runtimeMode';

import ThemedAppRoot from './components/App/ThemedAppRoot';
import { createAppQueryClient } from './appQueryClient';
import Layout from './components/Layout/Layout';
import { BrandMark } from './components/Layout/AppNav';
import { PageSkeleton } from './components/common/LoadingSkeletons';
import { PipelineProvider } from './contexts/PipelineContext';
import { MarketProvider } from './contexts/MarketContext';
import { useMarket } from './contexts/MarketContext';
import { RuntimeProvider, useRuntime } from './contexts/RuntimeContext';
import { StrategyProfileProvider } from './contexts/StrategyProfileContext';
import {
  PERSISTED_QUERY_CACHE_BUSTER,
  shouldDehydratePersistedQuery,
} from './appQueryPersistence';
import { staticManifestQuery } from './static/dataClient';
import { isLiveOptionsAvailable } from './features/options/optionsAvailability';
import MarketScanPage from './pages/MarketScanPage';
import {
  loadBreadthPage,
  loadChatbotPage,
  loadEarningsCalendarPage,
  loadGroupRankingsPage,
  loadOperationsPage,
  loadOptionsPage,
  loadOptionsSymbolPage,
  loadScanPage,
  loadStockDetails,
  loadThemesPage,
  loadValidationPage,
  loaderForPath,
} from './pageLoaders';

// The landing page ships in the entry chunk: it is small, and lazy-loading it
// split its shared imports into a waterfall of tiny chunks. Every other page
// is lazy-loaded so its code stays out of the initial bundle.
const BootstrapSetupScreen = lazy(() => import('./components/App/BootstrapSetupScreen'));
const ServerLoginScreen = lazy(() => import('./components/App/ServerLoginScreen'));
const ScanPage = lazy(loadScanPage);
const StockDetails = lazy(loadStockDetails);
const BreadthPage = lazy(loadBreadthPage);
const GroupRankingsPage = lazy(loadGroupRankingsPage);
const ValidationPage = lazy(loadValidationPage);
const EarningsCalendarPage = lazy(loadEarningsCalendarPage);
const ThemesPage = lazy(loadThemesPage);
const EconomicThemeDetailPage = lazy(() => import('./features/themes/pages/EconomicThemeDetailPage'));
const ChatbotPage = lazy(loadChatbotPage);
const OperationsPage = lazy(loadOperationsPage);
const OptionsPage = lazy(loadOptionsPage);
const OptionsSymbolPage = lazy(loadOptionsSymbolPage);
const StaticAppShell = lazy(() => import('./static/StaticAppShell'));

// Fetch the landing page's code alongside /app-capabilities rather than after
// it: the router only asks for it once capabilities confirm the app renders.
// A failed fetch surfaces through lazy() when the route renders, so it is
// dropped here.
if (!STATIC_SITE_MODE && typeof window !== 'undefined') {
  loaderForPath(window.location.pathname)?.().catch(() => {});
}

function LiveOptionsRoute({ detail = false }) {
  const { features, marketCatalog, primaryMarket } = useRuntime();
  const { selectedMarket } = useMarket();
  const available = isLiveOptionsAvailable({
    features,
    marketCatalog,
    selectedMarket,
    primaryMarket,
  });
  if (!available) return <RedirectHomeOnceConfirmed />;
  return detail ? <OptionsSymbolPage /> : <OptionsPage />;
}

// In-app fallback for lazy page transitions (Layout chrome is already mounted,
// so a page-shaped skeleton in the content area is the right scope).
const PageLoadingFallback = () => <PageSkeleton />;

// Cached capabilities can hide a route the live ones enable, so a redirect
// that drops the URL waits for the live answer.
function RedirectHomeOnceConfirmed() {
  const { capabilitiesConfirmed } = useRuntime();
  return capabilitiesConfirmed ? <Navigate to="/" replace /> : <PageLoadingFallback />;
}

// Shown until we know whether to render the app, the login screen, or the
// bootstrap setup. Renders only static header chrome — no nav links, no
// providers, no data queries — so it's safe to show before auth state is known,
// while still giving the user immediate visual structure instead of a bare
// spinner.
const AppLoadingScreen = ({ label = 'Stock Scanner' }) => (
  <Box sx={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
    <AppBar position="static">
      <Toolbar variant="dense" sx={{ minHeight: 52 }}>
        <BrandMark label={label} />
      </Toolbar>
    </AppBar>
    <Container maxWidth="xl" sx={{ mt: 1 }}>
      <PageSkeleton label="Loading Stock Scanner" />
    </Container>
  </Box>
);

const queryClient = createAppQueryClient();

// Every static page waits on the manifest: fetch it alongside the shell's code.
if (STATIC_SITE_MODE) {
  queryClient.prefetchQuery(staticManifestQuery);
}

// Persist the query cache to localStorage so a page refresh paints last-known
// data immediately instead of an empty shell. Restored capabilities open the
// runtimeReady gate only when they describe the plain app (authenticated or no
// auth, no bootstrap); a restored logged-out or bootstrap state waits for the
// live check. Stale restored data refetches in the background per staleTime.
const queryCachePersister = createSyncStoragePersister({
  storage: typeof window !== 'undefined' ? window.localStorage : undefined,
  key: 'stockscanner-query-cache',
  throttleTime: 3000,
  // On a quota error, drop the oldest query and retry instead of silently
  // skipping the write (which would leave an older snapshot to restore).
  retry: removeOldestQuery,
});

// Keep persistence policy outside this component file so Fast Refresh remains
// limited to React component exports.
const persistOptions = {
  persister: queryCachePersister,
  maxAge: 24 * 60 * 60 * 1000,
  buster: PERSISTED_QUERY_CACHE_BUSTER,
  dehydrateOptions: {
    shouldDehydrateQuery: (query) => (
      shouldDehydratePersistedQuery(query, queryClient.getQueryCache())
    ),
  },
};

function App() {
  const appShell = STATIC_SITE_MODE ? (
    // The static shell mounts its own chrome, so its cold start shows the same
    // app bar + skeleton frame instead of a bare skeleton flush to the edges.
    <Suspense fallback={<AppLoadingScreen label="Stock Scanner Daily" />}>
      <StaticAppShell />
    </Suspense>
  ) : (
    <RuntimeProvider>
      <AppShell />
    </RuntimeProvider>
  );

  const themedApp = <ThemedAppRoot>{appShell}</ThemedAppRoot>;

  // Static mode serves pre-baked JSON bundles that resolve synchronously —
  // persistence would only pause those queries during cache restore. Only
  // the live app persists its cache across reloads.
  if (STATIC_SITE_MODE) {
    return <QueryClientProvider client={queryClient}>{themedApp}</QueryClientProvider>;
  }

  return (
    <PersistQueryClientProvider client={queryClient} persistOptions={persistOptions}>
      {themedApp}
    </PersistQueryClientProvider>
  );
}

function AppShell() {
  const {
    auth,
    bootstrapRequired,
    bootstrapState,
    enabledMarkets,
    features,
    isLoggingIn,
    isStartingBootstrap,
    login,
    marketCatalog,
    primaryMarket,
    loginError,
    runtimeReady,
    startBootstrap,
    deploymentMarkets,
    bootstrapError,
  } = useRuntime();

  if (!runtimeReady) {
    return <AppLoadingScreen />;
  }

  if (auth?.required && !auth?.authenticated) {
    return (
      <Suspense fallback={<AppLoadingScreen />}>
        <ServerLoginScreen
          auth={auth}
          isLoggingIn={isLoggingIn}
          loginError={loginError}
          onLogin={login}
        />
      </Suspense>
    );
  }

  if (bootstrapRequired) {
    return (
      <Suspense fallback={<AppLoadingScreen />}>
        <BootstrapSetupScreen
          primaryMarket={primaryMarket}
          enabledMarkets={enabledMarkets}
          deploymentMarkets={deploymentMarkets}
          marketCatalog={marketCatalog}
          bootstrapState={bootstrapState}
          isStartingBootstrap={isStartingBootstrap}
          bootstrapError={bootstrapError}
          onStartBootstrap={startBootstrap}
        />
      </Suspense>
    );
  }

  const appRoutes = (
    <Router>
      <MarketProvider>
        <Layout>
          <Suspense fallback={<PageLoadingFallback />}>
            <Routes>
              <Route path="/" element={<MarketScanPage />} />
              <Route path="/scan" element={<ScanPage />} />
              <Route path="/breadth" element={<BreadthPage />} />
              <Route path="/groups" element={<GroupRankingsPage />} />
              <Route path="/validation" element={<ValidationPage />} />
              <Route path="/calendar" element={<EarningsCalendarPage />} />
              {features.themes && <Route path="/themes" element={<ThemesPage />} />}
              {features.themes && <Route path="/themes/:themeId" element={<EconomicThemeDetailPage />} />}
              {features.chatbot && <Route path="/chatbot" element={<ChatbotPage />} />}
              <Route path="/options" element={<LiveOptionsRoute />} />
              <Route path="/options/:symbol" element={<LiveOptionsRoute detail />} />
              <Route path="/stocks/:ticker" element={<StockDetails />} />
              <Route path="/operations" element={<OperationsPage />} />
              <Route path="*" element={<RedirectHomeOnceConfirmed />} />
            </Routes>
          </Suspense>
        </Layout>
      </MarketProvider>
    </Router>
  );

  const routedApp = (
    <StrategyProfileProvider>
      {appRoutes}
    </StrategyProfileProvider>
  );

  if (features.themes) {
    return <PipelineProvider>{routedApp}</PipelineProvider>;
  }

  return routedApp;
}

export default App;
