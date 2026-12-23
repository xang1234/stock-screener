import { useCallback, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  CircularProgress,
  Grid,
  MenuItem,
  Paper,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TextField,
  Typography,
} from '@mui/material';
import {
  StaticGenerationExpiredError,
  fetchStaticJson,
  resolveStaticMarketEntry,
  staticQueryOptions,
  useStaticGeneration,
  useStaticManifest,
} from '../dataClient';
import { TableSkeleton } from '../../components/common/LoadingSkeletons';
import { useStaticChartIndex } from '../chartClient';
import KeyMarketCard from '../../components/MarketScan/KeyMarketCard';
import StaticChartViewerModal from '../StaticChartViewerModalLazy';
import RankChangeCell from '../../components/shared/RankChangeCell';
import TickerCell from '../../components/common/TickerCell';
import { useStaticMarket } from '../StaticMarketContext';
import { marketFlag } from '../../utils/marketFlags';
import { MARKET_CAP_OPTIONS } from '../../features/scan/components/filterPanel/constants';
import { applyScanFilterDefaults } from '../../features/scan/defaultFilters';
import { filterStaticScanRows, sortStaticScanRows } from '../scanClient';
import DailyScanRowsTable from '../../components/shared/DailyScanRowsTable';
import CorrectionSurvivorsPanel from '../../components/shared/CorrectionSurvivorsPanel';
import MarketHealthExposure from '../../components/MarketScan/MarketHealthExposure';
import { buildFiltersFromPreset } from '../hooks/usePresetScreens';
import { formatSnapshotFreshnessLabel } from '../../utils/snapshotFreshness';
import { buildCorrectionSurvivorSummary } from '../../features/opportunityState/correctionSurvivorSummary';
import StaticCotSection from '../components/StaticCotSection';
import StaticEarningsCalendarSection from '../components/StaticEarningsCalendarSection';

// Two key-market cards per row stop fitting below ~300px (e.g. a phone at 200% zoom).
const ONE_COLUMN_WHEN_NARROW = { '@media (max-width: 299.95px)': { flexBasis: '100%', maxWidth: '100%' } };

const EMPTY_RESULTS = [];

// Still, not pulsing: dozens of animated cells repaint every frame and starve
// the main thread that is reading the scan chunks.
const ScanTableSkeleton = ({ label }) => (
  <Box sx={{ mb: 2 }}>
    <TableSkeleton label={label} rows={10} columns={7} animation={false} />
  </Box>
);
const DEFAULT_TOP_RESULTS = 20;
const LEADERS_SCREEN_ID = 'leaders_in_leading_groups';
const CORRECTION_SURVIVORS_SCREEN_ID = 'correction_survivors';

// home.json's dashboard_sections name rows by symbol; rows_by_symbol holds each once.
const hydrateDashboardRows = (sections, symbols) => (symbols || [])
  .map((symbol) => sections.rows_by_symbol[symbol])
  .filter(Boolean);

const formatNumber = (value, digits = 0) => {
  if (value == null) return '-';
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
};

function StaticHomePage() {
  const manifestQuery = useStaticManifest();
  const { selectedMarket } = useStaticMarket();
  const marketEntry = useMemo(
    () => resolveStaticMarketEntry(manifestQuery.data, selectedMarket),
    [manifestQuery.data, selectedMarket],
  );
  const { generation, dataRoot } = useStaticGeneration();
  const homeQuery = useQuery(staticQueryOptions({
    key: ['staticHome', marketEntry.pages?.home?.path],
    generation,
    // The generation marks the precomputed chart entries as current (see isCurrentChartIndex).
    queryFn: async () => ({ ...(await fetchStaticJson(marketEntry.pages.home.path, dataRoot)), generation }),
    enabled: Boolean(marketEntry.pages?.home?.path),
  }));
  const dashboardSections = homeQuery.data?.dashboard_sections?.rows_by_symbol
    ? homeQuery.data.dashboard_sections
    : null;
  // Wait for current-generation home.json: when it carries dashboard_sections,
  // the scan bundle and chart index are never downloaded.
  const needsScanBundle = Boolean(homeQuery.data)
    && !homeQuery.isPlaceholderData
    && !dashboardSections;
  const scanBundleQuery = useQuery(staticQueryOptions({
    key: ['staticHomeScanRows', marketEntry.pages?.scan?.path],
    generation,
    queryFn: async () => {
      const scanManifest = await fetchStaticJson(marketEntry.pages.scan.path, dataRoot);
      const rowsBySymbol = new Map(
        (scanManifest.initial_rows || []).map((row) => [row.symbol, row])
      );
      const chunkResults = await Promise.allSettled(
        (scanManifest.chunks || []).map((chunk) => fetchStaticJson(chunk.path, dataRoot))
      );
      // A replaced generation is not a partial result: let the tab move on.
      const expired = chunkResults.find(
        (result) => result.status === 'rejected' && result.reason instanceof StaticGenerationExpiredError
      );
      if (expired) throw expired.reason;
      const successfulChunks = chunkResults
        .filter((result) => result.status === 'fulfilled')
        .map((result) => result.value);
      successfulChunks.forEach((payload) => {
        (payload.rows || []).forEach((row) => {
          rowsBySymbol.set(row.symbol, row);
        });
      });
      const failedChunks = chunkResults.filter((result) => result.status === 'rejected');
      const rowsTotal = Number(scanManifest.rows_total);
      return {
        rows: Array.from(rowsBySymbol.values()),
        defaultFilters: scanManifest.default_filters || {},
        presetScreens: scanManifest.preset_screens || [],
        complete: failedChunks.length === 0
          && Number.isFinite(rowsTotal)
          && rowsBySymbol.size >= rowsTotal,
      };
    },
    enabled: Boolean(marketEntry.pages?.scan?.path) && needsScanBundle,
    gcTime: Infinity,
  }));
  const chartIndexQuery = useStaticChartIndex(marketEntry.assets?.charts?.path, needsScanBundle);
  const homeGeneration = homeQuery.data?.generation;
  const chartIndex = useMemo(
    () => (dashboardSections
      ? { symbols: dashboardSections.chart_entries || [], generation: homeGeneration }
      : chartIndexQuery.data),
    [chartIndexQuery.data, dashboardSections, homeGeneration],
  );

  const [chartModalOpen, setChartModalOpen] = useState(false);
  const [selectedChartSymbol, setSelectedChartSymbol] = useState(null);
  const [modalNavigationSymbols, setModalNavigationSymbols] = useState([]);
  const [marketCapMin, setMarketCapMin] = useState('');
  const topGroups = homeQuery.data?.top_groups ?? EMPTY_RESULTS;
  const scanDefaultFilters = useMemo(
    () => (dashboardSections ? dashboardSections.default_filters : scanBundleQuery.data?.defaultFilters) ?? {},
    [dashboardSections, scanBundleQuery.data?.defaultFilters]
  );
  const topCandidateFilters = useMemo(
    () => applyScanFilterDefaults({
      ...scanDefaultFilters,
      ...(marketCapMin !== '' ? { marketCapUsd: { min: Number(marketCapMin), max: null } } : {}),
    }),
    [marketCapMin, scanDefaultFilters]
  );
  const scanRows = scanBundleQuery.data?.rows ?? EMPTY_RESULTS;
  const scanBundleComplete = Boolean(dashboardSections) || scanBundleQuery.data?.complete === true;
  const topResults = useMemo(() => {
    if (dashboardSections) {
      const top = dashboardSections.top_candidates || {};
      return hydrateDashboardRows(
        dashboardSections,
        marketCapMin === '' ? top.default : top.by_market_cap_min?.[String(marketCapMin)],
      );
    }
    return sortStaticScanRows(
      filterStaticScanRows(scanRows, topCandidateFilters),
      'composite_score',
      'desc'
    ).slice(0, DEFAULT_TOP_RESULTS);
  }, [dashboardSections, marketCapMin, scanRows, topCandidateFilters]);
  const leadingGroupScreen = useMemo(
    () => scanBundleQuery.data?.presetScreens?.find((screen) => screen.id === LEADERS_SCREEN_ID) ?? null,
    [scanBundleQuery.data?.presetScreens]
  );
  const leadingGroupRows = useMemo(() => {
    if (dashboardSections) {
      return hydrateDashboardRows(dashboardSections, dashboardSections.leaders?.symbols);
    }
    if (!leadingGroupScreen) {
      return EMPTY_RESULTS;
    }
    return sortStaticScanRows(
      filterStaticScanRows(scanRows, buildFiltersFromPreset(leadingGroupScreen)),
      leadingGroupScreen.sort_by,
      leadingGroupScreen.sort_order
    ).slice(0, DEFAULT_TOP_RESULTS);
  }, [dashboardSections, leadingGroupScreen, scanRows]);
  const opportunityStateEnabled = marketEntry.features?.opportunity_state === true;
  const correctionSurvivorsScreen = useMemo(() => {
    if (!opportunityStateEnabled) return null;
    return scanBundleQuery.data?.presetScreens?.find(
      (screen) => screen.id === CORRECTION_SURVIVORS_SCREEN_ID
    ) ?? null;
  }, [opportunityStateEnabled, scanBundleQuery.data?.presetScreens]);
  const correctionSurvivorRows = useMemo(() => {
    if (!opportunityStateEnabled) return EMPTY_RESULTS;
    if (dashboardSections) {
      return hydrateDashboardRows(dashboardSections, dashboardSections.correction_survivors?.symbols);
    }
    if (!correctionSurvivorsScreen) return EMPTY_RESULTS;
    return sortStaticScanRows(
      filterStaticScanRows(scanRows, buildFiltersFromPreset(correctionSurvivorsScreen)),
      correctionSurvivorsScreen.sort_by,
      correctionSurvivorsScreen.sort_order,
    );
  }, [correctionSurvivorsScreen, dashboardSections, opportunityStateEnabled, scanRows]);
  const correctionSurvivorSummary = useMemo(() => {
    if (!opportunityStateEnabled) return null;
    if (dashboardSections) {
      const survivors = dashboardSections.correction_survivors;
      if (survivors?.complete !== true) return buildCorrectionSurvivorSummary([], { complete: false });
      return {
        available: true,
        complete: true,
        count: survivors.count,
        counts_by_action_state: survivors.counts_by_action_state,
        rows: correctionSurvivorRows,
      };
    }
    return buildCorrectionSurvivorSummary(correctionSurvivorRows, {
      complete: Boolean(correctionSurvivorsScreen) && scanBundleQuery.data?.complete === true,
    });
  }, [
    correctionSurvivorRows,
    correctionSurvivorsScreen,
    dashboardSections,
    opportunityStateEnabled,
    scanBundleQuery.data?.complete,
  ]);

  const chartEntries = useMemo(() => chartIndex?.symbols || [], [chartIndex]);
  const chartEnabledSymbols = useMemo(() => new Set(chartEntries.map((e) => e.symbol)), [chartEntries]);
  const topNavigationSymbols = useMemo(
    () => topResults.map((r) => r.symbol).filter((s) => chartEnabledSymbols.has(s)),
    [topResults, chartEnabledSymbols],
  );
  const leadingGroupNavigationSymbols = useMemo(
    () => leadingGroupRows.map((r) => r.symbol).filter((s) => chartEnabledSymbols.has(s)),
    [leadingGroupRows, chartEnabledSymbols],
  );
  const correctionSurvivorNavigationSymbols = useMemo(
    () => correctionSurvivorRows
      .slice(0, DEFAULT_TOP_RESULTS)
      .map((row) => row.symbol)
      .filter((symbol) => chartEnabledSymbols.has(symbol)),
    [chartEnabledSymbols, correctionSurvivorRows],
  );
  const leadingGroupMinVolume = dashboardSections
    ? dashboardSections.leaders?.min_volume
    : leadingGroupScreen?.filters?.minVolume;
  const leadingGroupSubtitle = leadingGroupMinVolume == null
    ? 'Top 20 by report card: group rank <=40, RS >=80.'
    : `Top 20 by report card: group rank <=40, RS >=80, dollar volume >= ${formatNumber(leadingGroupMinVolume)}.`;

  // Stable props let the memoized sections skip the render when scan rows land.
  const handleRowClick = useCallback((symbol, navigationSymbols) => {
    if (chartEnabledSymbols.has(symbol)) {
      setSelectedChartSymbol(symbol);
      setModalNavigationSymbols(navigationSymbols);
      setChartModalOpen(true);
    }
  }, [chartEnabledSymbols]);
  const keyMarkets = useMemo(
    () => (homeQuery.data?.key_markets || [])
      .map((item) => ({
        ...item,
        _closes: (item.history || []).map((h) => h.close).filter((c) => c != null),
      }))
      .filter((item) => item.latest_close != null && item._closes.length > 1),
    [homeQuery.data?.key_markets],
  );
  const marketCapAction = useMemo(() => (
    <TextField
      select
      size="small"
      label="Mkt Cap"
      value={marketCapMin}
      onChange={(event) => {
        const nextValue = event.target.value;
        setMarketCapMin(nextValue === '' ? '' : Number(nextValue));
      }}
      sx={{ minWidth: 140 }}
    >
      <MenuItem value="">All</MenuItem>
      {MARKET_CAP_OPTIONS.map((option) => (
        <MenuItem key={option.value} value={option.value}>
          {option.label}
        </MenuItem>
      ))}
    </TextField>
  ), [marketCapMin]);
  // The snapshot renders without waiting on the multi-megabyte scan bundle;
  // only the scan sections hold placeholders until it lands.
  const scanBundleLoading = !dashboardSections && scanBundleQuery.isLoading;

  if (manifestQuery.isLoading || homeQuery.isLoading) {
    return (
      <Box display="flex" justifyContent="center" py={8}>
        <CircularProgress />
      </Box>
    );
  }

  if (manifestQuery.isError || homeQuery.isError) {
    return (
      <Alert severity="error">
        Failed to load the daily snapshot.
      </Alert>
    );
  }

  const home = homeQuery.data;
  const freshness = home?.freshness || {};
  const marketDisplay = home?.market_display_name || marketEntry.display_name;
  const flag = marketFlag(marketEntry.market);


  return (
    <Box>
      <Box
        sx={{
          display: 'flex',
          alignItems: 'baseline',
          justifyContent: 'space-between',
          flexWrap: 'wrap',
          columnGap: 2,
          rowGap: 0.5,
          mb: 2,
        }}
      >
        <Typography variant="h5" sx={{ fontWeight: 700, letterSpacing: '-0.5px' }}>
          {flag ? `${flag}  ` : ''}{marketDisplay} Snapshot
        </Typography>
        <Typography
          variant="caption"
          color="text.secondary"
          sx={{ fontFamily: 'monospace', fontSize: '11px' }}
        >
          {formatSnapshotFreshnessLabel(freshness)}
        </Typography>
      </Box>

      <Grid container spacing={1.5} sx={{ mb: 2 }}>
        {keyMarkets.map((item) => (
          <Grid item xs={6} sm={4} lg={2.4} key={item.symbol} sx={ONE_COLUMN_WHEN_NARROW}>
            <KeyMarketCard item={item} currency={item.currency} />
          </Grid>
        ))}
      </Grid>

      <MarketHealthExposure exposure={home?.market_health_exposure} />

      {marketEntry.market === 'US' ? <StaticCotSection manifest={manifestQuery.data} /> : null}

      {opportunityStateEnabled ? (
        <CorrectionSurvivorsPanel
          summary={correctionSurvivorSummary}
          loading={scanBundleLoading}
          posture={home?.market_health_exposure}
          chartEnabledSymbols={chartEnabledSymbols}
          navigationSymbols={correctionSurvivorNavigationSymbols}
          onOpenChart={handleRowClick}
        />
      ) : null}

      {scanBundleLoading ? (
        <>
          <ScanTableSkeleton label="Loading top scan candidates" />
          <ScanTableSkeleton label="Loading leaders in leading groups" />
        </>
      ) : null}

      {!scanBundleLoading && !scanBundleComplete ? (
        <Alert severity="warning" sx={{ mb: 2 }}>
          Scan rankings unavailable
        </Alert>
      ) : null}

      {scanBundleComplete ? (
        <DailyScanRowsTable
          testId="top-scan-candidates-section"
          title="Top Scan Candidates"
          subtitle={
            topCandidateFilters.minVolume == null
              ? 'No default liquidity floor. Click a row for chart details.'
              : `Dollar volume >= ${formatNumber(topCandidateFilters.minVolume)}. Click a row for chart details.`
          }
          rows={topResults}
          chartEnabledSymbols={chartEnabledSymbols}
          navigationSymbols={topNavigationSymbols}
          onOpenChart={handleRowClick}
          emptyMessage="No scan candidates match the current filters."
          showRating
          action={marketCapAction}
        />
      ) : null}

      {scanBundleComplete ? (
        <DailyScanRowsTable
          testId="leaders-in-leading-groups-section"
          title="Leaders in Leading Groups"
          subtitle={leadingGroupSubtitle}
          rows={leadingGroupRows}
          chartEnabledSymbols={chartEnabledSymbols}
          navigationSymbols={leadingGroupNavigationSymbols}
          onOpenChart={handleRowClick}
          emptyMessage="No leaders in leading groups match the current snapshot."
          showRs
          priceSparklineWidth={195}
          priceSparklineInnerWidth={150}
        />
      ) : null}

      <Paper elevation={0} sx={{ p: 1.5, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 600, fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px', mb: 0.5 }}>
          Top 10 Groups
        </Typography>
        <TableContainer>
          <Table size="small" sx={{ minWidth: 520 }}>
            <TableHead>
              <TableRow>
                <TableCell align="center">Rank</TableCell>
                <TableCell>Group</TableCell>
                <TableCell align="right">1W</TableCell>
                <TableCell align="right">1M</TableCell>
                <TableCell>Top Stock</TableCell>
              </TableRow>
            </TableHead>
            <TableBody>
              {topGroups.map((group) => (
                <TableRow key={group.industry_group}>
                  <TableCell align="center" sx={{ fontFamily: 'monospace', fontWeight: 600 }}>{group.rank}</TableCell>
                  <TableCell>{group.industry_group}</TableCell>
                  <TableCell align="right"><RankChangeCell value={group.rank_change_1w} /></TableCell>
                  <TableCell align="right"><RankChangeCell value={group.rank_change_1m} /></TableCell>
                  <TableCell>
                    <TickerCell symbol={group.top_symbol} companyName={group.top_symbol_name} />
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        </TableContainer>
      </Paper>

      <StaticEarningsCalendarSection
        earningsCalendar={home?.earnings_calendar}
        chartEnabledSymbols={chartEnabledSymbols}
        onOpenChart={handleRowClick}
      />

      <StaticChartViewerModal
        open={chartModalOpen}
        onClose={() => setChartModalOpen(false)}
        initialSymbol={selectedChartSymbol}
        chartIndex={chartIndex}
        navigationSymbols={modalNavigationSymbols}
      />
    </Box>
  );
}

export default StaticHomePage;
