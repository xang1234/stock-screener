import { useEffect, useMemo, useRef, useState } from 'react';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Card,
  CardActionArea,
  CardContent,
  Chip,
  CircularProgress,
  Container,
  Grid,
  Stack,
  Typography,
} from '@mui/material';
import PlayArrowIcon from '@mui/icons-material/PlayArrow';
import {
  dismissAlert,
  getAlerts,
  getCandidateThemeQueue,
  getEmergingThemes,
  getFailedItemsCount,
  getL1Categories,
  getL1Rankings,
  getMergeSuggestions,
  getPipelineObservability,
  getThemeRankings,
  getThemesBootstrap,
  runPipelineAsync,
} from '../../../api/themes';
import {
  getEconomicTaxonomyReview,
  getEconomicThemes,
} from '../../../api/economicThemes';
import EconomicTaxonomyReview from '../../../components/Themes/EconomicTaxonomyReview';
import ManageSourcesModal from '../../../components/Themes/ManageSourcesModal';
import ThemeSourcesModal from '../../../components/Themes/ThemeSourcesModal';
import ThemeReviewDialog from '../../../components/Themes/ThemeReviewDialog';
import ThemeSettingsDialog from '../../../components/Themes/ThemeSettingsDialog';
import ArticleBrowserModal from '../../../components/Themes/ArticleBrowserModal';
import ModelSettingsModal from '../../../components/Themes/ModelSettingsModal';
import ThemeTaxonomyTable from '../../../components/Themes/ThemeTaxonomyTable';
import { usePipeline } from '../../../contexts/usePipeline';
import { useRuntime } from '../../../contexts/RuntimeContext';
import { DEFAULT_SOURCE_TYPES } from '../constants';
import ThemeDetailModal from '../components/ThemeDetailModal';
import EconomicThemeDetailModal from '../components/EconomicThemeDetailModal';
import ThemeInsightsCards from '../components/ThemeInsightsCards';
import ThemesFiltersPanel from '../components/ThemesFiltersPanel';
import ThemesPageHeader from '../components/ThemesPageHeader';
import ThemesRankingsTable from '../components/ThemesRankingsTable';
import {
  recordThemeEvent,
  selectTheme,
  useDocumentVisible,
  useThemeMeasurement,
} from '../measurement/themeSession';
import SocialThemePulse from '../../socialSignals/SocialThemePulse';
import { useMarket } from '../../../contexts/MarketContext';

const PAGE_SIZE = 50;
const VALID_THEME_VIEWS = new Set(['grouped', 'flat']);
const ECONOMIC_METRICS = [
  ['technical_attention', 'Technical Attention'],
  ['fundamental_attention', 'Fundamental Attention'],
  ['narrative_attention', 'Narrative Attention'],
  ['emerging', 'Emerging'],
  ['broad_confirmation', 'Broad Confirmation'],
];

const metricValue = (metric) => {
  if (metric?.availability !== 'available') return 'Unavailable';
  if (metric.percentile !== null && metric.percentile !== undefined) {
    return `${Number(metric.percentile).toFixed(0)} pct`;
  }
  return metric.raw_value ?? 'Available';
};

function ThemesPage() {
  const [selectedTab, setSelectedTab] = useState('all');
  const [selectedTheme, setSelectedTheme] = useState(null);
  const [orderBy, setOrderBy] = useState('rank');
  const [order, setOrder] = useState('asc');
  const [sourcesTheme, setSourcesTheme] = useState(null);
  const [selectedSourceTypes, setSelectedSourceTypes] = useState(DEFAULT_SOURCE_TYPES);
  const [reviewDialogOpen, setReviewDialogOpen] = useState(false);
  const [reviewDialogTab, setReviewDialogTab] = useState(0);
  const [settingsDialogOpen, setSettingsDialogOpen] = useState(false);
  const [settingsDialogTab, setSettingsDialogTab] = useState(0);
  const [sourcesManagerOpen, setSourcesManagerOpen] = useState(false);
  const [articleBrowserOpen, setArticleBrowserOpen] = useState(false);
  const [modelSettingsOpen, setModelSettingsOpen] = useState(false);
  const [selectedPipeline, setSelectedPipeline] = useState('technical');
  const [page, setPage] = useState(0);
  const [themeView, setThemeView] = useState(() => {
    const storedThemeView = localStorage.getItem('themeView');
    return VALID_THEME_VIEWS.has(storedThemeView) ? storedThemeView : 'grouped';
  });
  const [categoryFilter, setCategoryFilter] = useState(null);
  const [bootstrapSettledVariants, setBootstrapSettledVariants] = useState({});
  const [dismissingAlertId, setDismissingAlertId] = useState(null);
  const [selectedEconomicThemeId, setSelectedEconomicThemeId] = useState(null);

  const { runtimeReady, features = {} } = useRuntime();
  const { selectedMarket } = useMarket();
  const { isPipelineRunning, lastFinishedAt = 0, startPipeline } = usePipeline();
  const queryClient = useQueryClient();
  // Rankings and observability change when the pipeline runs; idle views do not poll.
  const pipelineRefetchInterval = isPipelineRunning ? 60_000 : false;

  const economicCatalogQuery = useQuery({
    queryKey: ['economicThemes', 'current'],
    queryFn: () => getEconomicThemes(),
    enabled: runtimeReady,
    retry: false,
    // Beat publishes economic generations on its own clock and retires old
    // ones, so an open page keeps following the catalog.
    refetchInterval: 60_000,
    staleTime: 60_000,
  });
  const economicCatalog = economicCatalogQuery.data;
  const selectedEconomicTheme = (economicCatalog?.themes || []).find(
    (theme) => theme.economic_theme_id === selectedEconomicThemeId,
  ) || null;
  const economicMode = economicCatalog?.generation?.authority_mode === 'economic';
  // A failed load keeps the authority this tab last saw.
  useThemeMeasurement(economicCatalog ? economicMode : undefined);
  const pageVisible = useDocumentVisible();
  const catalogFailed = economicCatalogQuery.isError && !economicCatalog;
  const catalogOutcomeSentRef = useRef(false);
  const generationId = economicCatalog?.generation_id;
  const themeCount = economicCatalog?.themes?.length ?? 0;
  // Latched: a refetch with no data goes back to pending, and that flicker
  // must not re-run the arrival entry below.
  const [catalogSettled, setCatalogSettled] = useState(false);
  if (!catalogSettled && (economicMode || catalogFailed)) setCatalogSettled(true);
  // Only arriving or returning to the tab is a visit; the catalog's 60 s
  // refetch must not start a session in a tab left idle.
  // economicMode too: a fresh tab learns the authority only from a loaded catalog.
  useEffect(() => {
    if (pageVisible && catalogSettled) recordThemeEvent('entry', 'overview'); // a live session ignores it
  }, [catalogSettled, economicMode, pageVisible]);
  useEffect(() => {
    if (!pageVisible || !catalogSettled || catalogOutcomeSentRef.current) return;
    // Spent only once recorded, so a load that recovers still reports ready.
    catalogOutcomeSentRef.current = economicMode
      ? recordThemeEvent('catalog_ready', 'overview', { generationId, eligibleCount: themeCount })
      : recordThemeEvent('catalog_error', 'overview');
  }, [catalogSettled, economicMode, generationId, pageVisible, themeCount]);
  const openEconomicTheme = (theme) => {
    // A click after the session lapsed starts a new one.
    recordThemeEvent('entry', 'overview');
    recordThemeEvent('theme_open', 'overview', {
      themeId: theme.economic_theme_id,
      generationId,
    });
    selectTheme(theme, generationId);
    setSelectedEconomicThemeId(theme.economic_theme_id);
  };
  const economicReviewQuery = useQuery({
    queryKey: ['economicTaxonomyReview', economicCatalog?.generation_id],
    queryFn: () => getEconomicTaxonomyReview({
      generationId: economicCatalog.generation_id,
    }),
    enabled: runtimeReady && Boolean(economicCatalog?.generation_id),
    retry: false,
    staleTime: 60_000,
  });

  const bootstrapVariantKey = `${selectedPipeline}:${themeView}`;
  const bootstrapSettled = Boolean(bootstrapSettledVariants[bootstrapVariantKey]);
  const authorityResolved = !economicCatalogQuery.isPending;
  const liveQueriesEnabled = runtimeReady && authorityResolved && !economicMode && bootstrapSettled;

  const handleSourceTypeToggle = (sourceType) => {
    setSelectedSourceTypes((previous) => {
      if (previous.includes(sourceType)) {
        if (previous.length === 1) {
          return previous;
        }
        return previous.filter((source) => source !== sourceType);
      }
      return [...previous, sourceType];
    });
  };

  const handleTabChange = (_, value) => {
    setSelectedTab(value);
    setPage(0);
  };

  const handleSourceTypeToggleWithReset = (sourceType) => {
    handleSourceTypeToggle(sourceType);
    setPage(0);
  };

  const handlePipelineChangeWithReset = (_, newPipeline) => {
    if (newPipeline !== null) {
      setSelectedPipeline(newPipeline);
      setPage(0);
      setCategoryFilter(null);
    }
  };

  const {
    data: rankingsData,
    isLoading: isLoadingRankings,
    error: errorRankings,
    refetch: refetchRankings,
  } = useQuery({
    queryKey: ['themeRankings', selectedTab, selectedSourceTypes, selectedPipeline, page],
    queryFn: () =>
      getThemeRankings(
        PAGE_SIZE,
        selectedTab === 'all' ? null : selectedTab,
        selectedSourceTypes,
        selectedPipeline,
        page * PAGE_SIZE
      ),
    enabled: liveQueriesEnabled && themeView === 'flat',
    refetchInterval: pipelineRefetchInterval,
    staleTime: 60_000,
  });

  const { data: groupedRankingsData, refetch: refetchGroupedRankings } = useQuery({
    queryKey: ['l1Rankings', selectedPipeline, null, 0, 'momentum_score', 'desc'],
    queryFn: () =>
      getL1Rankings({
        pipeline: selectedPipeline,
        category: null,
        limit: PAGE_SIZE,
        offset: 0,
        sortBy: 'momentum_score',
        sortOrder: 'desc',
      }),
    enabled: liveQueriesEnabled && themeView === 'grouped',
    staleTime: 60_000,
  });

  const { data: emerging, isLoading: isLoadingEmerging } = useQuery({
    queryKey: ['emergingThemes', selectedPipeline],
    queryFn: () => getEmergingThemes(1.5, 3, selectedPipeline),
    enabled: liveQueriesEnabled,
    staleTime: 60_000,
  });

  const { data: alerts, isLoading: isLoadingAlerts } = useQuery({
    queryKey: ['themeAlerts'],
    queryFn: () => getAlerts(false, 50),
    enabled: liveQueriesEnabled,
    staleTime: 60_000,
  });

  const themesBootstrapQuery = useQuery({
    queryKey: ['themesBootstrap', selectedPipeline, themeView],
    queryFn: () => getThemesBootstrap({ pipeline: selectedPipeline, themeView }),
    enabled: authorityResolved && !economicMode && !bootstrapSettled,
    retry: false,
    staleTime: 60_000,
  });
  const isBootstrappingVariant = !bootstrapSettled && themesBootstrapQuery.isPending;

  useEffect(() => {
    if (themesBootstrapQuery.isError) {
      setBootstrapSettledVariants((previous) => ({ ...previous, [bootstrapVariantKey]: true }));
      return;
    }
    if (!themesBootstrapQuery.isSuccess) {
      return;
    }
    if (themesBootstrapQuery.data?.is_stale) {
      setBootstrapSettledVariants((previous) => ({ ...previous, [bootstrapVariantKey]: true }));
      return;
    }

    const payload = themesBootstrapQuery.data?.payload ?? {};
    queryClient.setQueryData(['emergingThemes', selectedPipeline], payload.emerging ?? null);
    queryClient.setQueryData(['themeAlerts'], payload.alerts ?? null);
    queryClient.setQueryData(['mergeSuggestions', 'pending'], { total: payload.pending_merge_count ?? 0, suggestions: [] });
    queryClient.setQueryData(['candidateThemeQueue', selectedPipeline, 'summary'], payload.candidate_queue_summary ?? null);
    queryClient.setQueryData(['failedItemsCount', selectedPipeline], payload.failed_items_count ?? null);
    queryClient.setQueryData(['pipelineObservability', selectedPipeline], payload.observability ?? null);

    if (payload.l1_categories) {
      queryClient.setQueryData(['l1Categories', selectedPipeline], payload.l1_categories);
    }
    if (payload.l1_rankings) {
      queryClient.setQueryData(['l1Rankings', selectedPipeline, null, 0, 'momentum_score', 'desc'], payload.l1_rankings);
    }
    if (payload.rankings) {
      queryClient.setQueryData(['themeRankings', 'all', DEFAULT_SOURCE_TYPES, selectedPipeline, 0], payload.rankings);
    }

    setBootstrapSettledVariants((previous) => ({ ...previous, [bootstrapVariantKey]: true }));
  }, [
    bootstrapVariantKey,
    queryClient,
    selectedPipeline,
    themesBootstrapQuery.data,
    themesBootstrapQuery.isError,
    themesBootstrapQuery.isSuccess,
  ]);

  const dismissMutation = useMutation({
    mutationFn: dismissAlert,
    onMutate: async (alertId) => {
      setDismissingAlertId(alertId);
      await queryClient.cancelQueries({ queryKey: ['themeAlerts'] });
      const previousAlerts = queryClient.getQueryData(['themeAlerts']);
      queryClient.setQueryData(['themeAlerts'], (old) => {
        if (!old) {
          return old;
        }
        return {
          ...old,
          total: old.total - 1,
          unread: old.alerts.find((alert) => alert.id === alertId && !alert.is_read) ? old.unread - 1 : old.unread,
          alerts: old.alerts.filter((alert) => alert.id !== alertId),
        };
      });
      return { previousAlerts };
    },
    onError: (_, __, context) => {
      if (context?.previousAlerts) {
        queryClient.setQueryData(['themeAlerts'], context.previousAlerts);
      }
    },
    onSettled: () => {
      setDismissingAlertId(null);
      queryClient.invalidateQueries({ queryKey: ['themeAlerts'] });
    },
  });

  const handleDismissAlert = (alertId) => {
    dismissMutation.mutate(alertId);
  };

  const { data: pendingMerges } = useQuery({
    queryKey: ['mergeSuggestions', 'pending'],
    queryFn: () => getMergeSuggestions('pending', 100),
    enabled: liveQueriesEnabled,
    staleTime: 60_000,
  });

  const { data: candidateQueueSummary } = useQuery({
    queryKey: ['candidateThemeQueue', selectedPipeline, 'summary'],
    queryFn: () => getCandidateThemeQueue({ limit: 1, offset: 0, pipeline: selectedPipeline }),
    enabled: liveQueriesEnabled,
    staleTime: 60_000,
  });

  const { data: failedCount } = useQuery({
    queryKey: ['failedItemsCount', selectedPipeline],
    queryFn: () => getFailedItemsCount(selectedPipeline),
    enabled: liveQueriesEnabled,
    staleTime: 60_000,
  });

  const { data: l1Categories } = useQuery({
    queryKey: ['l1Categories', selectedPipeline],
    queryFn: () => getL1Categories(selectedPipeline),
    enabled: liveQueriesEnabled && themeView === 'grouped',
    staleTime: 60_000,
  });

  const {
    data: observability,
    isLoading: isLoadingObservability,
    refetch: refetchObservability,
  } = useQuery({
    queryKey: ['pipelineObservability', selectedPipeline],
    queryFn: () => getPipelineObservability(selectedPipeline, 30),
    enabled: liveQueriesEnabled,
    refetchInterval: pipelineRefetchInterval,
    staleTime: 60_000,
  });

  // If a tracked run ended while themesBootstrap was still in flight, its
  // pre-completion payload could seed observability and rankings right before
  // live queries enable. Invalidate them once live queries become active so
  // fresh data loads.
  useEffect(() => {
    if (liveQueriesEnabled && lastFinishedAt > 0) {
      queryClient.invalidateQueries({ queryKey: ['pipelineObservability', selectedPipeline] });
      queryClient.invalidateQueries({ queryKey: ['themeRankings'] });
      queryClient.invalidateQueries({ queryKey: ['l1Rankings', selectedPipeline] });
    }
  }, [liveQueriesEnabled, lastFinishedAt, selectedPipeline, queryClient]);

  const handleViewChange = (_, newView) => {
    if (newView !== null && VALID_THEME_VIEWS.has(newView)) {
      setThemeView(newView);
      localStorage.setItem('themeView', newView);
      setPage(0);
    }
  };

  const handleRunPipeline = async (lookbackDays = null) => {
    try {
      const result = await runPipelineAsync(selectedPipeline, lookbackDays);
      startPipeline(result.run_id);
    } catch (error) {
      console.error('Pipeline error:', error);
    }
  };

  const handleSort = (property) => {
    const isAsc = orderBy === property && order === 'asc';
    setOrder(isAsc ? 'desc' : 'asc');
    setOrderBy(property);
  };

  const sortedRankings = useMemo(() => {
    if (!rankingsData?.rankings) {
      return [];
    }
    return [...rankingsData.rankings].sort((a, b) => {
      let left = a[orderBy];
      let right = b[orderBy];

      if (left === null || left === undefined) {
        left = order === 'asc' ? Infinity : -Infinity;
      }
      if (right === null || right === undefined) {
        right = order === 'asc' ? Infinity : -Infinity;
      }
      if (order === 'asc') {
        return left < right ? -1 : left > right ? 1 : 0;
      }
      return left > right ? -1 : left < right ? 1 : 0;
    });
  }, [rankingsData?.rankings, orderBy, order]);

  const topTrendingThemes = useMemo(() => {
    if (themeView === 'grouped') {
      return (groupedRankingsData?.rankings ?? []).slice(0, 5).map((theme) => ({
        id: theme.id,
        name: theme.display_name,
        rank: theme.rank,
        momentum_score: theme.momentum_score,
      }));
    }
    return (rankingsData?.rankings ?? []).slice(0, 5).map((theme) => ({
      id: theme.theme_cluster_id,
      name: theme.theme,
      rank: theme.rank,
      momentum_score: theme.momentum_score,
    }));
  }, [groupedRankingsData?.rankings, rankingsData?.rankings, themeView]);

  const pendingReviewCount =
    (pendingMerges?.total ?? pendingMerges?.suggestions?.length ?? pendingMerges?.length ?? 0) +
    (candidateQueueSummary?.total || 0);

  const handleRefresh = () => {
    refetchObservability();
    if (themeView === 'grouped') {
      refetchGroupedRankings();
      return;
    }
    refetchRankings();
  };

  if (!runtimeReady) {
    return (
      <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
        <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
          <CircularProgress />
        </Box>
      </Container>
    );
  }

  if (economicCatalogQuery.isPending) {
    return (
      <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
        <Box display="flex" justifyContent="center" alignItems="center" minHeight="400px">
          <CircularProgress />
        </Box>
      </Container>
    );
  }

  if (economicMode) {
    return (
      <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
        <Stack
          direction={{ xs: 'column', md: 'row' }}
          justifyContent="space-between"
          alignItems={{ xs: 'flex-start', md: 'center' }}
          spacing={2}
          sx={{ mb: 3 }}
        >
          <Box>
            <Typography variant="h4">Economic Themes</Typography>
            <Typography color="text.secondary">
              Global taxonomy · generation {economicCatalog.generation_id}
            </Typography>
          </Box>
          <Stack direction="row" spacing={1}>
            {/* Ingested sources still feed economic evidence (#471). */}
            <Button variant="outlined" onClick={() => setSourcesManagerOpen(true)}>
              Content sources
            </Button>
            <Button
              variant="outlined"
              onClick={() => economicReviewQuery.refetch()}
              disabled={economicReviewQuery.isFetching}
            >
              Refresh taxonomy review
            </Button>
          </Stack>
        </Stack>

        <Grid container spacing={2}>
          {(economicCatalog.themes || []).map((theme) => (
            <Grid item xs={12} md={6} lg={4} key={theme.economic_theme_id}>
              <Card variant="outlined" sx={{ height: '100%' }}>
                <CardActionArea
                  sx={{ height: '100%', alignItems: 'stretch' }}
                  onClick={() => openEconomicTheme(theme)}
                >
                  <CardContent>
                    <Stack direction="row" justifyContent="space-between" gap={1}>
                      <Typography variant="h6">{theme.display_name}</Typography>
                      <Chip size="small" label={theme.lifecycle || 'unavailable'} />
                    </Stack>
                    <Typography color="text.secondary" sx={{ my: 1 }}>
                      {theme.definition || 'Definition unavailable.'}
                    </Typography>
                    <Stack spacing={0.5}>
                      {ECONOMIC_METRICS.map(([key, label]) => (
                        <Stack direction="row" justifyContent="space-between" key={key}>
                          <Typography variant="body2">{label}</Typography>
                          <Typography variant="body2" fontWeight={700}>
                            {metricValue(theme.metrics?.[key])}
                          </Typography>
                        </Stack>
                      ))}
                    </Stack>
                  </CardContent>
                </CardActionArea>
              </Card>
            </Grid>
          ))}
        </Grid>

        <Box sx={{ mt: 4 }}>
          <EconomicTaxonomyReview
            review={economicReviewQuery.data}
            onRefresh={() => economicReviewQuery.refetch()}
            isRefreshing={economicReviewQuery.isFetching}
          />
        </Box>

        <EconomicThemeDetailModal
          open={Boolean(selectedEconomicTheme)}
          theme={selectedEconomicTheme}
          generationId={economicCatalog.generation_id}
          onClose={() => setSelectedEconomicThemeId(null)}
        />
        <ManageSourcesModal
          open={sourcesManagerOpen}
          onClose={() => setSourcesManagerOpen(false)}
        />
      </Container>
    );
  }

  if (themeView === 'flat' && errorRankings) {
    return (
      <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
        <Alert severity="error">Error loading themes: {errorRankings.message}</Alert>
        <Box mt={2}>
          <Button
            variant="contained"
            startIcon={<PlayArrowIcon />}
            onClick={() => handleRunPipeline()}
            disabled={isPipelineRunning}
          >
            {isPipelineRunning ? 'Running Pipeline...' : 'Run Discovery Pipeline'}
          </Button>
        </Box>
      </Container>
    );
  }

  return (
    <Container maxWidth="xl" sx={{ mt: 4, mb: 4 }}>
      <ThemesPageHeader
        selectedPipeline={selectedPipeline}
        onPipelineChange={handlePipelineChangeWithReset}
        pendingReviewCount={pendingReviewCount}
        onOpenReview={() => {
          setReviewDialogTab(0);
          setReviewDialogOpen(true);
        }}
        onOpenArticles={() => setArticleBrowserOpen(true)}
        onOpenSettings={() => {
          setSettingsDialogTab(0);
          setSettingsDialogOpen(true);
        }}
        onOpenModelSettings={() => setModelSettingsOpen(true)}
        failedCount={failedCount?.failed_count || 0}
        isPipelineRunning={isPipelineRunning}
        onRunPipeline={handleRunPipeline}
        onRefresh={handleRefresh}
      />

      <ThemeInsightsCards
        emerging={emerging}
        isLoadingEmerging={isLoadingEmerging}
        topTrendingThemes={topTrendingThemes}
        onSelectTheme={setSelectedTheme}
        observability={observability}
        isLoadingObservability={isLoadingObservability}
        alerts={alerts}
        isLoadingAlerts={isLoadingAlerts}
        onDismissAlert={handleDismissAlert}
        dismissingAlertId={dismissingAlertId}
      />

      <SocialThemePulse enabled={Boolean(features.social_signals)} market={selectedMarket} />

      <ThemesFiltersPanel
        themeView={themeView}
        onViewChange={handleViewChange}
        l1Categories={l1Categories}
        categoryFilter={categoryFilter}
        onCategoryFilterChange={setCategoryFilter}
        selectedTab={selectedTab}
        onTabChange={handleTabChange}
        selectedSourceTypes={selectedSourceTypes}
        onSourceTypeToggle={handleSourceTypeToggleWithReset}
      />

      {themeView === 'grouped' ? (
        isBootstrappingVariant ? (
          <Box display="flex" justifyContent="center" alignItems="center" minHeight="300px">
            <CircularProgress />
          </Box>
        ) : (
          <ThemeTaxonomyTable
            pipeline={selectedPipeline}
            categoryFilter={categoryFilter}
            onThemeClick={(theme) => setSelectedTheme(theme)}
          />
        )
      ) : (
        <ThemesRankingsTable
          isLoading={isBootstrappingVariant || isLoadingRankings}
          rankingsData={rankingsData}
          sortedRankings={sortedRankings}
          orderBy={orderBy}
          order={order}
          onSort={handleSort}
          page={page}
          onPageChange={setPage}
          selectedPipeline={selectedPipeline}
          onSelectTheme={setSelectedTheme}
          onOpenSources={setSourcesTheme}
        />
      )}

      {selectedTheme && (
        <ThemeDetailModal
          themeId={selectedTheme.id}
          themeName={selectedTheme.name}
          selectedPipeline={selectedPipeline}
          open={Boolean(selectedTheme)}
          onClose={() => setSelectedTheme(null)}
        />
      )}

      {sourcesTheme && (
        <ThemeSourcesModal
          open={Boolean(sourcesTheme)}
          onClose={() => setSourcesTheme(null)}
          themeId={sourcesTheme.id}
          themeName={sourcesTheme.name}
        />
      )}

      <ThemeReviewDialog
        open={reviewDialogOpen}
        onClose={() => setReviewDialogOpen(false)}
        pipeline={selectedPipeline}
        initialTab={reviewDialogTab}
        mergeCount={pendingMerges?.total ?? pendingMerges?.suggestions?.length ?? pendingMerges?.length ?? 0}
        candidateCount={candidateQueueSummary?.total || 0}
      />

      <ThemeSettingsDialog
        open={settingsDialogOpen}
        onClose={() => setSettingsDialogOpen(false)}
        pipeline={selectedPipeline}
        initialTab={settingsDialogTab}
      />

      <ArticleBrowserModal
        open={articleBrowserOpen}
        onClose={() => setArticleBrowserOpen(false)}
        pipeline={selectedPipeline}
      />

      <ModelSettingsModal open={modelSettingsOpen} onClose={() => setModelSettingsOpen(false)} />

      {economicCatalog?.generation_id && (
        <Box sx={{ mt: 4 }}>
          <Alert severity="info" sx={{ mb: 2 }}>
            Economic Taxonomy preview — production remains on the legacy theme view.
          </Alert>
          <EconomicTaxonomyReview
            review={economicReviewQuery.data}
            onRefresh={() => economicReviewQuery.refetch()}
            isRefreshing={economicReviewQuery.isFetching}
          />
        </Box>
      )}
    </Container>
  );
}

export default ThemesPage;
