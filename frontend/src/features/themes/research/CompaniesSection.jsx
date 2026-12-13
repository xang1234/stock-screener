import { lazy, Suspense, useMemo, useState } from 'react';
import { Link as RouterLink, useLocation, useNavigate } from 'react-router-dom';
import {
  Checkbox,
  Chip,
  IconButton,
  Link,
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
import { useMarket } from '../../../contexts/MarketContext';
import { scanSymbolsPath } from '../../scan/universeSelection';
import CompanyActionBar from './CompanyActionBar';
import {
  companyKey,
  companyMarkets,
  defaultMarket,
  isDirect,
  preflightCompanies,
  symbolOf,
} from './companyActionModel';
import { formatStrength, humanize } from './researchModel';

const WatchlistChartModal = lazy(() => import('../../../components/MarketScan/WatchlistChartModal'));

function ExposureChip({ exposure }) {
  const strength = formatStrength(exposure.exposure_strength);
  const parts = [
    humanize(exposure.exposure_kind) ?? 'Unclassified',
    strength === null ? 'strength not rated' : `strength ${strength}`,
    humanize(exposure.directness),
  ];
  return <Chip size="small" variant="outlined" label={parts.filter(Boolean).join(' · ')} />;
}

function Companies({ theme, onOpenCompany }) {
  const groups = theme.exposures;
  const navigate = useNavigate();
  const location = useLocation();
  const { selectableMarkets, selectedMarket } = useMarket();
  // Choices saved on this history entry before leaving, so Back restores them.
  const saved = location.state?.companyAction;
  const restored = saved?.themeId === theme.economic_theme_id ? saved : null;
  const [scope, setScope] = useState(restored?.scope ?? 'all');
  const [pickedMarket, setPickedMarket] = useState(restored?.market ?? null);
  const [selectedKeys, setSelectedKeys] = useState(() => new Set(restored?.selected));
  const [chartSymbol, setChartSymbol] = useState(null);
  const [handoffFailed, setHandoffFailed] = useState(false);

  const markets = useMemo(() => companyMarkets(groups, selectableMarkets), [groups, selectableMarkets]);
  const market = pickedMarket ?? defaultMarket(markets, selectedMarket);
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

  const remember = () => navigate(`${location.pathname}${location.search}`, {
    replace: true,
    state: {
      ...location.state,
      companyAction: {
        themeId: theme.economic_theme_id, scope, market: pickedMarket, selected: [...selectedKeys],
      },
    },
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

  const toggle = (key) => setSelectedKeys((current) => {
    const next = new Set(current);
    if (!next.delete(key)) next.add(key);
    return next;
  });

  const openChart = (symbol) => {
    onOpenCompany(symbol);
    setChartSymbol(symbol);
  };

  return (
    <>
      <CompanyActionBar
        scope={scope}
        scopeCounts={scopeCounts}
        onScopeChange={setScope}
        markets={markets}
        market={market}
        onMarketChange={setPickedMarket}
        preflight={preflight}
        onScreen={screen}
        handoffFailed={handoffFailed}
        onDismissHandoffFailure={() => setHandoffFailed(false)}
      />
      <TableContainer>
        <Table size="small" aria-label="Companies exposed to this theme">
          <TableHead>
            <TableRow>
              {selecting && (
                <TableCell padding="checkbox">
                  <Checkbox
                    checked={allSelected}
                    indeterminate={scopeCounts.selected > 0 && !allSelected}
                    disabled={selectableKeys.length === 0}
                    onChange={() => setSelectedKeys(new Set(allSelected ? [] : selectableKeys))}
                    inputProps={{ 'aria-label': 'Select all companies' }}
                  />
                </TableCell>
              )}
              <TableCell>Stock</TableCell>
              <TableCell>Market</TableCell>
              <TableCell>Exposure</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {groups.map((group) => {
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
                  <TableCell>
                    <Stack direction="row" spacing={0.5} useFlexGap flexWrap="wrap">
                      {group.exposures.map((row) => (
                        <ExposureChip key={row.exposure_id} exposure={row} />
                      ))}
                    </Stack>
                  </TableCell>
                </TableRow>
              );
            })}
          </TableBody>
        </Table>
      </TableContainer>
      {chartSymbol && (
        <Suspense fallback={null}>
          <WatchlistChartModal open onClose={() => setChartSymbol(null)} initialSymbol={chartSymbol} symbols={chartSymbols} />
        </Suspense>
      )}
    </>
  );
}

export default function CompaniesSection({ theme, onOpenCompany }) {
  const groups = theme.exposures;
  if (!Array.isArray(groups)) {
    return <Typography color="text.secondary">Companies were not published for this theme.</Typography>;
  }
  if (groups.length === 0) {
    return <Typography color="text.secondary">No companies are linked to this theme.</Typography>;
  }
  const exposure = theme.exposure ?? {};
  const unresolved = exposure.unresolved_exposure_count;
  return (
    <Stack spacing={1.5}>
      <Typography color="text.secondary">
        {exposure.security_count ?? 'Unknown number of'} stocks
        {exposure.markets?.length ? ` in ${exposure.markets.join(', ')}` : ''}.
        {unresolved > 0 && ` ${unresolved} ${unresolved === 1 ? 'exposure' : 'exposures'} could not be matched to a listed security.`}
      </Typography>
      <Companies theme={theme} onOpenCompany={onOpenCompany} />
    </Stack>
  );
}
