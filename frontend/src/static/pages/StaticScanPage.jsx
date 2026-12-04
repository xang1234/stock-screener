import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Paper,
  Typography,
} from '@mui/material';
import FilterPanel from '../../components/Scan/FilterPanel';
import GuidedFilterBuilderDialog from '../../features/scan/components/GuidedFilterBuilderDialog';
import ResultsTable from '../../components/Scan/ResultsTable';
import {
  fetchStaticJson,
  resolveStaticMarketEntry,
  staticScanManifestQuery,
  useStaticGeneration,
  useStaticManifest,
} from '../dataClient';
import { useStaticChartIndex } from '../chartClient';
import {
  applyScanFilterDefaults,
  buildDefaultScanFilters,
} from '../../features/scan/defaultFilters';
import { normalizeScanFilterOptions } from '../../features/scan/filterOptions';
import { paginateStaticScanRows, sortStaticScanRows } from '../scanClient';
import StaticChartViewerModal from '../StaticChartViewerModalLazy';
import ScreenSelector from '../components/ScreenSelector';
import { usePresetScreens, buildFiltersFromPreset } from '../hooks/usePresetScreens';
import { useStaticMarket } from '../StaticMarketContext';
import {
  annotateExpressionMatches,
} from '../../features/scan/filterExpressionEvaluator';
import {
  stableExpressionKey,
} from '../../features/scan/filterExpressionModel';
import {
  filterPresetsForOpportunityCapability,
  resolveStaticOpportunityCapability,
} from '../../features/scan/opportunityCapabilityPolicy';
import { useOpportunityCapabilityTransition } from '../../features/scan/hooks/useOpportunityCapabilityTransition';
import {
  legacyFiltersToExpression,
} from '../../features/scan/legacyFilterExpression';
import {
  createFilterState,
  filterStateReducer,
  selectQuickFilters,
} from '../../features/scan/filterState';
import { PageSkeleton } from '../../components/common/LoadingSkeletons';

// Matches the browser's per-origin HTTP/1.1 connection limit.
const HYDRATION_CONCURRENCY = 6;

function StaticScanPage() {
  const manifestQuery = useStaticManifest();
  const { selectedMarket } = useStaticMarket();
  const marketEntry = useMemo(
    () => resolveStaticMarketEntry(manifestQuery.data, selectedMarket),
    [manifestQuery.data, selectedMarket],
  );
  const { generation, dataRoot } = useStaticGeneration();
  const scanPath = marketEntry.pages?.scan?.path;
  const scanManifestQuery = useQuery(staticScanManifestQuery(scanPath, { generation, dataRoot }));
  // A new data generation must not reset the user's filters, sort or page
  // size: those defaults apply once per scan (market), not per publish.
  const defaultsAppliedFor = useRef(null);
  const chartIndexQuery = useStaticChartIndex(
    scanManifestQuery.data?.charts?.path,
    !scanManifestQuery.isPlaceholderData,
  );

  const [filterState, dispatchFilterState] = useReducer(
    filterStateReducer,
    { defaultFilters: buildDefaultScanFilters() },
    createFilterState,
  );
  const appliedExpression = filterState.committedExpression;
  const filters = useMemo(() => selectQuickFilters(filterState), [filterState]);
  const [logicBuilderOpen, setLogicBuilderOpen] = useState(false);
  const [showFilters, setShowFilters] = useState(true);
  const [page, setPage] = useState(1);
  const [perPage, setPerPage] = useState(50);
  const [sortBy, setSortBy] = useState('composite_score');
  const [sortOrder, setSortOrder] = useState('desc');
  const [chartModalOpen, setChartModalOpen] = useState(false);
  const [selectedChartSymbol, setSelectedChartSymbol] = useState(null);
  const [hydrationState, setHydrationState] = useState({
    status: 'idle',
    rows: [],
    loadedRows: 0,
    error: null,
  });
  const sectionDefaultExpanded = useMemo(
    () => ({
      fundamental: false,
      technical: false,
      rating: false,
    }),
    []
  );
  const manifestDefaultFilterValues = useMemo(
    () => scanManifestQuery.data?.default_filters ?? {},
    [scanManifestQuery.data?.default_filters]
  );
  const manifestDefaultFilters = useMemo(
    () => applyScanFilterDefaults(manifestDefaultFilterValues),
    [manifestDefaultFilterValues]
  );
  const manifestDefaultSortBy = scanManifestQuery.data?.sort?.field ?? 'composite_score';
  const manifestDefaultSortOrder = scanManifestQuery.data?.sort?.order ?? 'desc';
  const showOpportunityState = resolveStaticOpportunityCapability(marketEntry);
  const presetScreens = useMemo(() => {
    const screens = scanManifestQuery.data?.preset_screens;
    if (!Array.isArray(screens)) {
      return screens;
    }
    return filterPresetsForOpportunityCapability(
      screens,
      Boolean(scanManifestQuery.data),
      showOpportunityState,
    );
  }, [scanManifestQuery.data, showOpportunityState]);

  useEffect(() => {
    if (!scanManifestQuery.data || scanManifestQuery.isPlaceholderData) {
      return;
    }
    if (defaultsAppliedFor.current === scanPath) {
      return;
    }
    defaultsAppliedFor.current = scanPath;
    if (scanManifestQuery.data.default_page_size) {
      setPerPage(scanManifestQuery.data.default_page_size);
    }
    if (scanManifestQuery.data.sort?.field) {
      setSortBy(scanManifestQuery.data.sort.field);
      setSortOrder(scanManifestQuery.data.sort.order || 'desc');
    }
    dispatchFilterState({
      type: 'reset-filters',
      defaultFilters: manifestDefaultFilters,
    });
  }, [manifestDefaultFilters, scanManifestQuery.data, scanManifestQuery.isPlaceholderData, scanPath]);

  useEffect(() => {
    const manifest = scanManifestQuery.data;
    // Placeholder data is the previous generation's manifest; its chunks
    // belong under the previous data root, so wait for the new manifest.
    if (!manifest || scanManifestQuery.isPlaceholderData) {
      return undefined;
    }

    const initialRows = Array.isArray(manifest.initial_rows) ? manifest.initial_rows : [];
    const totalRows = manifest.rows_total || initialRows.length;
    const chunks = Array.isArray(manifest.chunks) ? manifest.chunks : [];
    const rowsBySymbol = new Map(initialRows.map((row) => [row.symbol, row]));
    const initialLoadedRows = Math.min(rowsBySymbol.size, totalRows);

    if (!chunks.length || initialLoadedRows >= totalRows) {
      setHydrationState({
        status: 'complete',
        rows: initialRows,
        loadedRows: initialLoadedRows,
        error: null,
      });
      return undefined;
    }

    setHydrationState({
      status: 'loading',
      rows: initialRows,
      loadedRows: initialLoadedRows,
      error: null,
    });

    let cancelled = false;
    // Chunks land out of order; keep each in its slot so the committed rows
    // follow chunk order. Mid-hydration only the progress count changes, so
    // the table keeps rendering the exported first page.
    const chunkRows = new Array(chunks.length);
    const loadedSymbols = new Set(rowsBySymbol.keys());
    let nextChunk = 0;
    let failure = null;
    const fetchChunks = async () => {
      while (!cancelled && failure === null && nextChunk < chunks.length) {
        const index = nextChunk;
        nextChunk += 1;
        try {
          const payload = await fetchStaticJson(chunks[index].path, dataRoot);
          const rows = payload?.rows === undefined ? [] : payload.rows;
          if (!Array.isArray(rows)) {
            throw new Error('Invalid scan chunk payload');
          }
          chunkRows[index] = rows;
        } catch (error) {
          failure ??= error;
          return;
        }
        if (cancelled) {
          return;
        }
        chunkRows[index].forEach((row) => loadedSymbols.add(row.symbol));
        const loadedRows = Math.min(loadedSymbols.size, totalRows);
        setHydrationState((previous) => ({ ...previous, loadedRows }));
      }
    };
    const hydrateRows = async () => {
      await Promise.all(
        Array.from({ length: Math.min(HYDRATION_CONCURRENCY, chunks.length) }, fetchChunks),
      );
      if (cancelled) {
        return;
      }
      chunkRows.forEach((rows) => rows?.forEach((row) => rowsBySymbol.set(row.symbol, row)));
      const rows = Array.from(rowsBySymbol.values());
      setHydrationState({
        status: failure ? 'error' : 'complete',
        rows,
        loadedRows: Math.min(rows.length, totalRows),
        error: failure && (failure instanceof Error ? failure.message : 'Unknown hydration error'),
      });
    };

    void hydrateRows();

    return () => {
      cancelled = true;
    };
  }, [dataRoot, scanManifestQuery.data, scanManifestQuery.isPlaceholderData]);

  const hydrationComplete = hydrationState.status === 'complete';
  const hydratedRows = hydrationState.rows;
  const { activeScreenId, setActiveScreenId, matchCounts } = usePresetScreens({
    screens: presetScreens,
    allRows: hydratedRows,
    hydrationComplete,
  });

  const appliedQuery = useMemo(() => ({
      expression: appliedExpression,
      sortBy,
      sortOrder,
  }), [appliedExpression, sortBy, sortOrder]);
  const handleUnsupportedOpportunityQuery = useCallback((sanitized) => {
    dispatchFilterState({
      type: 'apply-expression',
      expression: sanitized.expression,
    });
    setSortBy(sanitized.sortBy);
    setSortOrder(sanitized.sortOrder);
    setActiveScreenId(null);
  }, [setActiveScreenId]);
  useOpportunityCapabilityTransition({
    capabilityResolved: Boolean(scanManifestQuery.data),
    available: showOpportunityState,
    query: appliedQuery,
    onSanitizedQuery: handleUnsupportedOpportunityQuery,
  });

  const handleSelectScreen = useCallback((screenId) => {
    setActiveScreenId(screenId);
    if (!screenId) {
      dispatchFilterState({
        type: 'reset-filters',
        defaultFilters: manifestDefaultFilters,
      });
      setSortBy(manifestDefaultSortBy);
      setSortOrder(manifestDefaultSortOrder);
    } else {
      const screen = presetScreens?.find((s) => s.id === screenId);
      if (screen) {
        dispatchFilterState({
          type: 'apply-expression',
          expression: screen.filter_expression
            || legacyFiltersToExpression(buildFiltersFromPreset(screen)),
        });
        setSortBy(screen.sort_by);
        setSortOrder(screen.sort_order);
      }
    }
  }, [
    presetScreens,
    manifestDefaultFilters,
    manifestDefaultSortBy,
    manifestDefaultSortOrder,
    setActiveScreenId,
  ]);

  const expressionKey = useMemo(
    () => stableExpressionKey(appliedExpression),
    [appliedExpression],
  );
  useEffect(() => {
    setPage(1);
  }, [expressionKey]);
  const handleQuickFiltersChange = useCallback((key, value) => {
    dispatchFilterState({ type: 'apply-quick-filter', key, value });
  }, []);
  const chartEntries = useMemo(
    () => chartIndexQuery.data?.symbols || [],
    [chartIndexQuery.data]
  );
  const chartEnabledSymbols = useMemo(
    () => new Set(chartEntries.map((entry) => entry.symbol)),
    [chartEntries]
  );
  const filteredRows = useMemo(
    () => (hydrationComplete
      ? annotateExpressionMatches(hydratedRows, appliedExpression)
      : hydratedRows),
    [appliedExpression, hydratedRows, hydrationComplete]
  );
  const sortedRows = useMemo(
    () => (
      hydrationComplete
        ? sortStaticScanRows(filteredRows, sortBy, sortOrder)
        : filteredRows
    ),
    [filteredRows, hydrationComplete, sortBy, sortOrder]
  );
  // A failed hydration keeps the rows it loaded, so they stay browsable.
  const pagingEnabled = hydrationComplete || hydrationState.status === 'error';
  const visiblePage = pagingEnabled ? page : 1;
  const pagedRows = useMemo(
    () => paginateStaticScanRows(sortedRows, visiblePage, perPage),
    [perPage, sortedRows, visiblePage]
  );
  const chartsAvailable = chartEnabledSymbols.size > 0;
  const isChartEnabled = useCallback(
    (symbol) => chartEnabledSymbols.has(symbol),
    [chartEnabledSymbols]
  );

  const handleOpenChart = (symbol) => {
    if (!isChartEnabled(symbol)) {
      return;
    }
    setSelectedChartSymbol(symbol);
    setChartModalOpen(true);
  };
  const navigationSymbols = useMemo(() => {
    const orderedRows = hydrationComplete ? sortedRows : pagedRows;
    return orderedRows
      .map((row) => row.symbol)
      .filter((symbol) => chartEnabledSymbols.has(symbol));
  }, [chartEnabledSymbols, hydrationComplete, pagedRows, sortedRows]);

  if (manifestQuery.isLoading || scanManifestQuery.isLoading) {
    return (
      <PageSkeleton label="Loading scan" />
    );
  }

  if (manifestQuery.isError || scanManifestQuery.isError) {
    return <Alert severity="error">Failed to load the static scan dataset.</Alert>;
  }

  return (
    <Box>
      <Typography variant="h5" sx={{ fontWeight: 700, letterSpacing: '-0.5px', mb: 0.5 }}>
        Daily Scan
      </Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 2, fontSize: '12px' }}>
        Run {scanManifestQuery.data.run_id} as of {scanManifestQuery.data.as_of_date}.
      </Typography>

      <Paper elevation={0} sx={{ p: 1.5, mb: 1.5, border: '1px solid', borderColor: 'divider' }}>
        <Box display="flex" alignItems="baseline" gap={1.5}>
          <Typography variant="body1" sx={{ fontFamily: 'monospace', fontWeight: 600 }}>
            {(hydrationComplete ? filteredRows.length : hydrationState.loadedRows).toLocaleString()}
          </Typography>
          <Typography variant="caption" color="text.disabled" sx={{ fontSize: '10px' }}>
            of {scanManifestQuery.data.rows_total.toLocaleString()} rows
            {scanManifestQuery.data.charts?.available
              ? ` · ${(scanManifestQuery.data.charts.symbols_total ?? scanManifestQuery.data.charts.limit).toLocaleString()} charts`
              : ''}
          </Typography>
        </Box>
      </Paper>

      {hydrationComplete && presetScreens?.length > 0 && (
        <ScreenSelector
          screens={presetScreens}
          activeScreenId={activeScreenId}
          onSelectScreen={handleSelectScreen}
          matchCounts={matchCounts}
        />
      )}

      {!hydrationComplete && (
        <Alert severity="info" sx={{ mb: 2 }}>
          Loading full scan dataset: {hydrationState.loadedRows.toLocaleString()} /{' '}
          {scanManifestQuery.data.rows_total.toLocaleString()} rows. Filtering and sorting unlock after hydration completes.
        </Alert>
      )}

      {hydrationState.status === 'error' && (
        <Alert severity="warning" sx={{ mb: 2 }}>
          Background hydration failed. Showing only the rows loaded before the failure.
        </Alert>
      )}

      {chartIndexQuery.isError && scanManifestQuery.data.charts?.path ? (
        <Alert severity="warning" sx={{ mb: 2 }}>
          Static chart payloads failed to load. Scan results remain available without chart modals.
        </Alert>
      ) : null}

      {hydrationComplete && (
        <FilterPanel
          filters={filters}
          onFilterChange={handleQuickFiltersChange}
          onReset={() => {
            dispatchFilterState({
              type: 'reset-filters',
              defaultFilters: manifestDefaultFilters,
            });
            setSortBy(manifestDefaultSortBy);
            setSortOrder(manifestDefaultSortOrder);
            setActiveScreenId(null);
          }}
          filterOptions={normalizeScanFilterOptions(scanManifestQuery.data.filter_options)}
          expanded={showFilters}
          onToggle={() => setShowFilters((previous) => !previous)}
          presetsEnabled={false}
          sectionDefaultExpanded={sectionDefaultExpanded}
          groupedFilteringEnabled
          expression={appliedExpression}
          onOpenLogicBuilder={() => setLogicBuilderOpen(true)}
        />
      )}

      <ResultsTable
        results={pagedRows}
        total={pagingEnabled ? sortedRows.length : pagedRows.length}
        page={visiblePage}
        perPage={perPage}
        sortBy={sortBy}
        sortOrder={sortOrder}
        onPageChange={pagingEnabled ? setPage : () => setPage(1)}
        onPerPageChange={pagingEnabled ? setPerPage : () => setPage(1)}
        onSortChange={(nextSortBy, nextSortOrder) => {
          if (!hydrationComplete) {
            return;
          }
          setSortBy(nextSortBy);
          setSortOrder(nextSortOrder);
          setPage(1);
        }}
        onOpenChart={chartsAvailable ? handleOpenChart : undefined}
        loading={false}
        showActions={chartsAvailable}
        showWatchlistMenu={false}
        isChartEnabled={isChartEnabled}
        sortingEnabled={hydrationComplete}
        showOpportunityState={showOpportunityState}
      />

      <StaticChartViewerModal
        open={chartModalOpen}
        onClose={() => setChartModalOpen(false)}
        initialSymbol={selectedChartSymbol}
        chartIndex={chartIndexQuery.data}
        navigationSymbols={navigationSymbols}
      />

      <GuidedFilterBuilderDialog
        open={logicBuilderOpen}
        expression={appliedExpression}
        onClose={() => setLogicBuilderOpen(false)}
        onApply={(nextExpression) => {
          dispatchFilterState({ type: 'apply-expression', expression: nextExpression });
          setPage(1);
          setActiveScreenId(null);
          setLogicBuilderOpen(false);
        }}
        filterOptions={normalizeScanFilterOptions(scanManifestQuery.data.filter_options)}
        opportunityStateAvailable={showOpportunityState}
      />
    </Box>
  );
}

export default StaticScanPage;
