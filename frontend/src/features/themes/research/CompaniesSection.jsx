import { lazy, Suspense, useId, useMemo, useState } from 'react';
import { Link as RouterLink, useLocation, useNavigate } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Button,
  Checkbox,
  Chip,
  IconButton,
  Link,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import ShowChartIcon from '@mui/icons-material/ShowChart';
import { getEconomicThemeCompanies } from '../../../api/economicThemes';
import { useMarket } from '../../../contexts/MarketContext';
import { scanSymbolsPath } from '../../scan/universeSelection';
import CompanyActionBar from './CompanyActionBar';
import {
  companyKey,
  isDirect,
  preflightCompanies,
  symbolOf,
} from './companyActionModel';
import {
  formatRating,
  scanFreshness,
  scanRowsByCompany,
  scanStatus,
  scanSummary,
  setupText,
  stageText,
} from './marketContextModel';
import { exposureLabel } from './researchModel';

const WatchlistChartModal = lazy(() => import('../../../components/MarketScan/WatchlistChartModal'));

const PREVIEW_COMPANIES = 6;

const STATUS_COLOR = { Pass: 'success.main', Fail: 'error.main', Unknown: 'text.secondary' };

function ScanContext({ market, result }) {
  if (!market) return null;
  if (result.isError) {
    return (
      <Alert severity="warning" action={<Button color="inherit" onClick={() => result.refetch()}>Retry</Button>}>
        Could not load scan results for {market}. Screening and saving still work.
      </Alert>
    );
  }
  if (!result.data || result.data.market !== market) {
    return <Typography variant="body2" color="text.secondary">Loading the latest {market} scan…</Typography>;
  }
  const { scan, coverage } = result.data;
  if (!scan) return <Alert severity="info">No completed market scan in {market}. Scan columns show Unknown.</Alert>;
  const freshness = scanFreshness(scan);
  return (
    <Stack direction="row" spacing={1} alignItems="center" useFlexGap flexWrap="wrap">
      <Typography variant="body2" color="text.secondary">{scanSummary(scan, coverage)}</Typography>
      {freshness && <Chip size="small" variant="outlined" color={freshness.severity} label={freshness.label} />}
    </Stack>
  );
}

function scanCells(group, market, row) {
  if (!market) return ['—', '—', '—', '—'];
  if (group.market !== market) return ['—', '—', '—', group.market ? 'Other market' : '—'];
  if (!row) return ['—', '—', '—', '—'];
  const status = scanStatus(row);
  return [
    formatRating(row.rs_rating) ?? '—',
    stageText(row) ?? '—',
    setupText(row.setup) ?? '—',
    <>
      <Typography variant="body2" fontWeight={600} color={STATUS_COLOR[status.label]}>{status.label}</Typography>
      {status.reason && <Typography variant="caption" display="block" color="text.secondary">{status.reason}</Typography>}
    </>,
  ];
}

function Companies({
  theme, themeId, generationId, markets, market, choices, onChoicesChange, onOpenCompany, preview, onViewAll,
}) {
  const groups = theme.exposures;
  const navigate = useNavigate();
  const location = useLocation();
  const { selectableMarkets } = useMarket();
  const { scope } = choices;
  const selectedKeys = useMemo(() => new Set(choices.selected), [choices.selected]);
  const [chartSymbol, setChartSymbol] = useState(null);
  const [handoffFailed, setHandoffFailed] = useState(false);
  const scanJoin = useQuery({
    queryKey: ['economicThemeCompanies', themeId, generationId, market],
    queryFn: () => getEconomicThemeCompanies(themeId, { market, generationId }),
    enabled: Boolean(market),
    staleTime: 60_000,
  });
  const scanRows = useMemo(
    () => (scanJoin.isError ? new Map() : scanRowsByCompany(scanJoin.data, market)),
    [scanJoin.data, scanJoin.isError, market],
  );

  const preflight = useMemo(
    () => preflightCompanies(groups, { scope, selectedKeys, market, enabledMarkets: selectableMarkets }),
    [groups, market, scope, selectableMarkets, selectedKeys],
  );
  const selectableKeys = useMemo(() => groups.filter(symbolOf).map(companyKey), [groups]);
  const chartSymbols = useMemo(() => [...new Set(groups.map(symbolOf).filter(Boolean))], [groups]);
  const scopeCounts = {
    all: groups.length,
    direct: groups.filter(isDirect).length,
    selected: selectableKeys.filter((key) => selectedKeys.has(key)).length,
  };
  const selecting = scope === 'selected';
  const allSelected = scopeCounts.selected > 0 && scopeCounts.selected === selectableKeys.length;
  const labels = new Set(groups.flatMap((group) => group.exposures.map(exposureLabel)));
  const hasRationale = groups.some((group) => group.exposures.some((row) => row.rationale));
  const sharedExposure = labels.size === 1 && !hasRationale ? [...labels][0] : null;
  const rs = (group) => (group.market === market ? scanRows.get(companyKey(group))?.rs_rating : null) ?? -1;
  const hasRs = groups.some((group) => group.market === market && typeof scanRows.get(companyKey(group))?.rs_rating === 'number');
  const shown = preview ? [...groups].sort((a, b) => rs(b) - rs(a)).slice(0, PREVIEW_COMPANIES) : groups;

  const remember = () => navigate(`${location.pathname}${location.search}`, {
    replace: true,
    state: { ...location.state, companyAction: choices },
  });

  const screen = () => {
    let path;
    try {
      path = scanSymbolsPath(market, preflight.symbols);
    } catch {
      setHandoffFailed(true);
      return;
    }
    remember();
    navigate(path);
  };

  const toggle = (key) => {
    const next = new Set(selectedKeys);
    if (!next.delete(key)) next.add(key);
    onChoicesChange({ selected: [...next] });
  };

  const openChart = (symbol) => {
    onOpenCompany(symbol);
    setChartSymbol(symbol);
  };

  return (
    <>
      <CompanyActionBar
        scope={scope}
        scopeCounts={scopeCounts}
        onScopeChange={(next) => onChoicesChange({ scope: next })}
        markets={markets}
        market={market}
        onMarketChange={(next) => onChoicesChange({ market: next })}
        preflight={preflight}
        onScreen={screen}
        handoffFailed={handoffFailed}
        onDismissHandoffFailure={() => setHandoffFailed(false)}
      />
      <ScanContext market={market} result={scanJoin} />
      {(preview || sharedExposure) && (
        <Typography variant="body2" color="text.secondary">
          {[
            preview && (hasRs ? `Top ${shown.length} of ${groups.length} by RS` : `Showing ${shown.length} of ${groups.length}`),
            sharedExposure && `every stock: ${sharedExposure}`,
          ].filter(Boolean).join(' · ')}
        </Typography>
      )}
      <TableContainer>
        <Table size="small" aria-label={preview ? 'Top stocks in this theme' : 'Companies exposed to this theme'}>
          <TableHead>
            <TableRow>
              {selecting && (
                <TableCell padding="checkbox">
                  <Checkbox
                    checked={allSelected}
                    indeterminate={scopeCounts.selected > 0 && !allSelected}
                    disabled={selectableKeys.length === 0}
                    onChange={() => onChoicesChange({ selected: allSelected ? [] : selectableKeys })}
                    inputProps={{ 'aria-label': 'Select all companies' }}
                  />
                </TableCell>
              )}
              <TableCell>Stock</TableCell>
              <TableCell>Market</TableCell>
              <TableCell>RS</TableCell>
              <TableCell>Stage</TableCell>
              <TableCell>Setup</TableCell>
              <TableCell>Scan</TableCell>
              {!sharedExposure && <TableCell>Exposure</TableCell>}
            </TableRow>
          </TableHead>
          <TableBody>
            {shown.map((group) => {
              const key = companyKey(group);
              const symbol = symbolOf(group);
              return (
                <TableRow key={key} selected={selecting && selectedKeys.has(key)}>
                  {selecting && (
                    <TableCell padding="checkbox">
                      <Checkbox
                        checked={selectedKeys.has(key)}
                        disabled={!symbol}
                        onChange={() => toggle(key)}
                        inputProps={{ 'aria-label': `Select ${group.canonical_symbol ?? 'unmatched exposure'}` }}
                      />
                    </TableCell>
                  )}
                  <TableCell>
                    {group.canonical_symbol ? (
                      <Stack direction="row" alignItems="center" spacing={0.5}>
                        <Link
                          component={RouterLink}
                          to={`/stocks/${encodeURIComponent(group.canonical_symbol)}`}
                          onClick={() => {
                            remember();
                            onOpenCompany(group.canonical_symbol);
                          }}
                          fontWeight={600}
                        >
                          {group.canonical_symbol}
                        </Link>
                        {symbol && (
                          <IconButton size="small" aria-label={`Open chart for ${symbol}`} onClick={() => openChart(symbol)}>
                            <ShowChartIcon fontSize="inherit" />
                          </IconButton>
                        )}
                      </Stack>
                    ) : (
                      <Typography variant="body2" color="text.secondary">Symbol unavailable</Typography>
                    )}
                  </TableCell>
                  <TableCell>{group.market ?? 'Unavailable'}</TableCell>
                  {scanCells(group, market, scanRows.get(key)).map((cell, column) => (
                    <TableCell key={column}>{cell}</TableCell>
                  ))}
                  {!sharedExposure && (
                    <TableCell>
                      <Stack spacing={0.5}>
                        {group.exposures.map((row) => (
                          <div key={row.exposure_id}>
                            <Chip size="small" variant="outlined" label={exposureLabel(row)} />
                            {row.rationale && (
                              <Typography variant="caption" display="block" color="text.secondary">{row.rationale}</Typography>
                            )}
                          </div>
                        ))}
                      </Stack>
                    </TableCell>
                  )}
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </TableContainer>
      {preview && shown.length < groups.length && (
        <Button onClick={onViewAll} sx={{ alignSelf: 'flex-start' }}>View all {groups.length} in Stocks</Button>
      )}
      {chartSymbol && (
        <Suspense fallback={null}>
          <WatchlistChartModal open onClose={() => setChartSymbol(null)} initialSymbol={chartSymbol} symbols={chartSymbols} />
        </Suspense>
      )}
    </>
  );
}

export default function CompaniesSection({ theme, preview = false, ...props }) {
  const headingId = useId();
  const groups = theme.exposures;
  let empty = null;
  if (!Array.isArray(groups)) empty = 'Companies were not published for this theme.';
  else if (groups.length === 0) empty = 'No companies are linked to this theme.';
  if (preview) {
    return (
      <Paper variant="outlined" component="section" aria-labelledby={headingId} sx={{ p: 2 }}>
        <Stack spacing={1.5}>
          <Typography id={headingId} variant="h6" component="h2">Stocks in this theme</Typography>
          {empty
            ? <Typography color="text.secondary">{empty}</Typography>
            : <Companies theme={theme} preview {...props} />}
        </Stack>
      </Paper>
    );
  }
  if (empty) return <Typography color="text.secondary">{empty}</Typography>;
  const exposure = theme.exposure ?? {};
  const unresolved = exposure.unresolved_exposure_count;
  return (
    <Stack spacing={1.5}>
      <Typography color="text.secondary">
        {exposure.security_count ?? 'Unknown number of'} stocks
        {exposure.markets?.length ? ` in ${exposure.markets.join(', ')}` : ''}.
        {unresolved > 0 && ` ${unresolved} ${unresolved === 1 ? 'exposure' : 'exposures'} could not be matched to a listed security.`}
      </Typography>
      <Companies theme={theme} {...props} />
    </Stack>
  );
}
