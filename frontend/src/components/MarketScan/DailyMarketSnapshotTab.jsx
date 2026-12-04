import { lazy, Suspense, useCallback, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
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

import { getScanResults } from '../../api/scans';
import { dailySnapshotQuery } from '../../pageBootstrapQueries';
import KeyMarketCard from './KeyMarketCard';
import MarketHealthExposure from './MarketHealthExposure';
import ChartViewerModal from '../Scan/ChartViewerModalLazy';
import CorrectionSurvivorsPanel from '../shared/CorrectionSurvivorsPanel';
import DailyScanRowsTable from '../shared/DailyScanRowsTable';
import RankChangeCell from '../shared/RankChangeCell';
import TickerCell from '../common/TickerCell';
import { PageSkeleton } from '../common/LoadingSkeletons';
import { MARKET_CAP_OPTIONS } from '../../features/scan/components/filterPanel/constants';
import { useMarket } from '../../contexts/MarketContext';
import { marketFlag } from '../../utils/marketFlags';
import { formatSnapshotFreshnessLabel } from '../../utils/snapshotFreshness';

// Two key-market cards per row stop fitting below ~300px (e.g. a phone at 200% zoom).
const ONE_COLUMN_WHEN_NARROW = { '@media (max-width: 299.95px)': { flexBasis: '100%', maxWidth: '100%' } };

// Social signals are off by default, so their code loads only when shown.
const DailySocialSignalsCard = lazy(() => import('../../features/socialSignals/DailySocialSignalsCard'));

const EMPTY_ROWS = [];
const DEFAULT_TOP_RESULTS = 20;

function formatNumber(value, digits = 0) {
  if (value == null) return '-';
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function DailyMarketSnapshotTab({ showSocialSignals = false, onOpenSocialSignals }) {
  const { selectedMarket } = useMarket();
  const snapshotQuery = useQuery(dailySnapshotQuery(selectedMarket));
  const snapshot = snapshotQuery.data;
  const scanId = snapshot?.scan_id ?? null;
  const freshness = snapshot?.freshness ?? {};
  const minDollarVolume = snapshot?.top_candidates?.min_dollar_volume ?? null;

  const [marketCapMin, setMarketCapMin] = useState('');
  // The default view comes entirely from the aggregated snapshot payload;
  // a market-cap override re-queries the scan results for this scan only.
  const filteredResultsQuery = useQuery({
    queryKey: ['dailySnapshot', 'mcapFilter', scanId, marketCapMin, minDollarVolume],
    queryFn: () => getScanResults(scanId, {
      page: 1,
      per_page: DEFAULT_TOP_RESULTS,
      sort_by: 'composite_score',
      sort_order: 'desc',
      ...(minDollarVolume != null ? { min_volume: minDollarVolume } : {}),
      min_market_cap_usd: Number(marketCapMin),
      // Only the top rows render, so skip the server's COUNT(*) queries.
      include_counts: false,
    }),
    enabled: Boolean(scanId) && marketCapMin !== '',
    staleTime: 60_000,
    // Keep rows visible across market-cap bucket changes, but only within
    // the same scan — a market switch swaps the scan and must not show the
    // previous market's rows while loading.
    placeholderData: (previous, previousQuery) => (
      previousQuery?.queryKey?.[2] === scanId ? previous : undefined
    ),
  });

  const topResults = marketCapMin === ''
    ? (snapshot?.top_candidates?.rows ?? EMPTY_ROWS)
    : (filteredResultsQuery.data?.results ?? EMPTY_ROWS);
  const leaders = snapshot?.leaders?.rows ?? EMPTY_ROWS;
  const correctionSurvivorRows = snapshot?.correction_survivors?.rows ?? EMPTY_ROWS;
  const topGroups = useMemo(
    () => (snapshot?.top_groups ?? EMPTY_ROWS).slice(0, 10),
    [snapshot?.top_groups],
  );

  const keyMarkets = useMemo(() => (
    (snapshot?.key_markets ?? EMPTY_ROWS)
      .map((item) => ({
        ...item,
        closes: (item.history || []).map((h) => h.close).filter((c) => c != null),
      }))
      .filter((item) => item.latest_close != null && item.closes.length > 1)
  ), [snapshot]);

  const topResultSymbols = useMemo(() => {
    const seen = new Set();
    return topResults
      .map((row) => row?.symbol)
      .filter((symbol) => symbol && !seen.has(symbol) && seen.add(symbol));
  }, [topResults]);
  const leaderSymbols = useMemo(
    () => leaders.map((row) => row?.symbol).filter(Boolean),
    [leaders],
  );
  const correctionSurvivorSymbols = useMemo(
    () => correctionSurvivorRows.map((row) => row?.symbol).filter(Boolean),
    [correctionSurvivorRows],
  );

  const [chartModalOpen, setChartModalOpen] = useState(false);
  const [selectedSymbol, setSelectedSymbol] = useState(null);
  const [modalNavigationSymbols, setModalNavigationSymbols] = useState([]);

  // Stable props let the memoized tables skip re-rendering on unrelated state.
  // Both tables always pass their own navigation symbols.
  const handleRowClick = useCallback((symbol, navigationSymbols) => {
    setSelectedSymbol(symbol);
    setModalNavigationSymbols(navigationSymbols);
    setChartModalOpen(true);
  }, []);
  const handleCloseChart = useCallback(() => setChartModalOpen(false), []);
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
  // The closed modal renders nothing, so only build its rows while it is open.
  const modalRows = useMemo(() => {
    if (!chartModalOpen) return EMPTY_ROWS;
    const bySymbol = new Map();
    for (const rows of [topResults, leaders, correctionSurvivorRows]) {
      for (const row of rows) {
        if (!bySymbol.has(row.symbol)) bySymbol.set(row.symbol, row);
      }
    }
    return modalNavigationSymbols.map((symbol) => bySymbol.get(symbol)).filter(Boolean);
  }, [chartModalOpen, modalNavigationSymbols, topResults, leaders, correctionSurvivorRows]);

  if (snapshotQuery.isLoading) {
    return <PageSkeleton label="Loading daily snapshot" />;
  }

  if (snapshotQuery.isError) {
    return <Alert severity="error">Failed to load the daily snapshot.</Alert>;
  }

  const flag = marketFlag(snapshot?.market);
  const marketDisplay = snapshot?.market_display_name || snapshot?.market || '';
  const freshnessLabel = formatSnapshotFreshnessLabel(freshness);

  return (
    <Box sx={{ height: '100%', overflow: 'auto', pr: 1 }}>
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
          {freshnessLabel}
        </Typography>
      </Box>

      <Grid container spacing={1.5} sx={{ mb: 2 }}>
        {keyMarkets.map((item) => (
          <Grid item xs={6} sm={4} md={2.4} key={item.symbol} sx={ONE_COLUMN_WHEN_NARROW}>
            <KeyMarketCard item={item} currency={item.currency || 'USD'} />
          </Grid>
        ))}
      </Grid>

      <MarketHealthExposure exposure={snapshot?.market_health_exposure} />

      {showSocialSignals ? (
        <Suspense fallback={null}>
          <DailySocialSignalsCard market={selectedMarket} onOpen={onOpenSocialSignals} />
        </Suspense>
      ) : null}

      {snapshot?.correction_survivors?.available === true && (
        <CorrectionSurvivorsPanel
          summary={snapshot.correction_survivors}
          posture={snapshot?.market_health_exposure}
          navigationSymbols={correctionSurvivorSymbols}
          onOpenChart={scanId ? handleRowClick : null}
          opportunityTelemetrySurface="daily"
        />
      )}

      <DailyScanRowsTable
        title="Top Scan Candidates"
        subtitle={
          minDollarVolume == null
            ? 'No default liquidity floor. Click a row for chart details.'
            : `Dollar volume >= ${formatNumber(minDollarVolume)}. Click a row for chart details.`
        }
        rows={topResults}
        isLoading={marketCapMin !== '' && filteredResultsQuery.isLoading}
        isError={marketCapMin !== '' && filteredResultsQuery.isError}
        errorMessage="Failed to load scan candidates."
        emptyMessage="No scan candidates match the current filters."
        showRating
        navigationSymbols={topResultSymbols}
        onOpenChart={scanId ? handleRowClick : null}
        action={marketCapAction}
      />

      <DailyScanRowsTable
        title="Leaders in Leading Groups"
        subtitle={`Top 20 by report card: group rank <= ${snapshot?.leaders?.criteria?.max_group_rank ?? 40}, RS >= ${snapshot?.leaders?.criteria?.min_rs_rating ?? 80}${minDollarVolume != null ? `, dollar volume >= ${formatNumber(minDollarVolume)}` : ''}.`}
        rows={leaders}
        emptyMessage="No leaders in leading groups match the current snapshot."
        showRs
        navigationSymbols={leaderSymbols}
        onOpenChart={scanId ? handleRowClick : null}
      />

      <Paper elevation={0} sx={{ p: 1.5, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 600, fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px', mb: 0.5 }}>
          Top 10 Groups
        </Typography>
        <TableContainer>
          <Table size="small">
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
              {topGroups.length === 0 && (
                <TableRow>
                  <TableCell colSpan={5} align="center" sx={{ color: 'text.disabled', py: 2 }}>
                    No group rankings available.
                  </TableCell>
                </TableRow>
              )}
            </TableBody>
          </Table>
        </TableContainer>
      </Paper>

      {scanId && (
        <ChartViewerModal
          open={chartModalOpen}
          onClose={handleCloseChart}
          initialSymbol={selectedSymbol}
          scanId={scanId}
          filters={{}}
          sortBy="composite_score"
          sortOrder="desc"
          navigationSymbolsOverride={modalNavigationSymbols}
          currentPageResults={modalRows}
        />
      )}
    </Box>
  );
}

export default DailyMarketSnapshotTab;
