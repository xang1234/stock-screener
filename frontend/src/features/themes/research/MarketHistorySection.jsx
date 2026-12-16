import { lazy, Suspense, useId, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Skeleton,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import { getEconomicThemeMarketHistory } from '../../../api/economicThemes';
import { TableSkeleton } from '../../../components/common/LoadingSkeletons';
import { reasonText } from './marketContextModel';
import {
  DEFAULT_HISTORY_WINDOW,
  HISTORY_WINDOWS,
  breadthChangeCells,
  gapText,
  historyTable,
  indexBasis,
  latestReturns,
  scanCoverage,
} from './marketHistoryModel';

const MarketHistoryChart = lazy(() => import('./MarketHistoryChart'));

function Stat({ testId, label, value, detail }) {
  return (
    <Box data-testid={testId}>
      <Typography component="dt" variant="caption" color="text.secondary">{label}</Typography>
      <Typography component="dd" fontWeight={700} sx={{ m: 0 }}>{value}</Typography>
      {detail && <Typography component="dd" variant="body2" sx={{ m: 0 }}>{detail}</Typography>}
    </Box>
  );
}

function LatestStats({ view }) {
  const { latest } = view;
  const change = breadthChangeCells(latest.breadth_change);
  const grid = { display: 'grid', gridTemplateColumns: { xs: '1fr', sm: 'repeat(3, minmax(0, 1fr))' }, gap: 1.5, m: 0 };
  return (
    <Stack spacing={1}>
      <Typography variant="overline" component="h4" color="text.secondary" lineHeight={1.5}>
        {`Latest session ${latest.session_date}`}
      </Typography>
      <Box component="dl" sx={grid}>
        {latestReturns(latest, view.benchmark.symbol).map((row) => (
          <Box key={row.sessions} data-testid={`history-return-${row.sessions}`}>
            <Typography component="dt" variant="caption" color="text.secondary">{row.window}</Typography>
            <Typography component="dd" fontWeight={700} sx={{ m: 0 }}>{row.relative}</Typography>
            {row.detail && <Typography component="dd" variant="body2" sx={{ m: 0 }}>{row.detail}</Typography>}
            <Typography component="dd" variant="caption" color="text.secondary" sx={{ m: 0 }}>{row.top}</Typography>
          </Box>
        ))}
      </Box>
      <Box component="dl" sx={grid}>
        <Stat
          testId="history-breadth-change"
          label={`Above 50-session average, ${latest.breadth_change.sessions}-session change`}
          value={change.value}
          detail={change.detail}
        />
        <Stat testId="history-scan-coverage" label="Scan coverage" value={scanCoverage(latest)} />
        <Stat
          testId="history-priced"
          label="Members priced"
          value={`${latest.priced_count} of ${latest.eligible_count}${latest.missing_count > 0 ? ` (${latest.missing_count} missing)` : ''}`}
        />
      </Box>
    </Stack>
  );
}

function HistoryTable({ view, id }) {
  const { symbol } = view.benchmark;
  return (
    <TableContainer id={id} tabIndex={0} aria-label={`Session data for the theme basket and ${symbol}`} sx={{ maxHeight: 320 }}>
      <Table size="small" stickyHeader aria-label={`Basket and ${symbol} index by session`}>
        <TableHead>
          <TableRow>
            {['Session', 'Basket', symbol, 'Priced', 'Note'].map((label) => <TableCell key={label}>{label}</TableCell>)}
          </TableRow>
        </TableHead>
        <TableBody>
          {historyTable(view.series).map((row) => (
            <TableRow key={row.date}>
              <TableCell sx={{ whiteSpace: 'nowrap' }}>{row.date}</TableCell>
              <TableCell>{row.basket}</TableCell>
              <TableCell>{row.benchmark}</TableCell>
              <TableCell sx={{ whiteSpace: 'nowrap' }}>{row.priced}</TableCell>
              <TableCell>{row.note}</TableCell>
            </TableRow>
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
}

function History({ view }) {
  const tableId = useId();
  const [showTable, setShowTable] = useState(false);
  const { symbol, currency, timezone } = view.benchmark;
  const rebalances = view.series.filter((point) => point.rebalanced).length;
  return (
    <Stack spacing={2}>
      <Typography variant="body2" color="text.secondary">
        {`vs ${symbol} · ${currency} · ${timezone} sessions · ${view.price_convention === 'adj_close' ? 'adjusted closes' : view.price_convention}`}
      </Typography>
      <Stack spacing={1}>
        <Suspense fallback={<Skeleton variant="rounded" height={240} />}>
          <MarketHistoryChart series={view.series} symbol={symbol} />
        </Suspense>
        {[
          indexBasis(view.series, symbol),
          rebalances > 0 && `R marks ${rebalances} ${rebalances === 1 ? 'rebalance' : 'rebalances'} to a newer publication’s members.`,
          gapText(view.series),
        ].filter(Boolean).map((line) => (
          <Typography key={line} variant="caption" color="text.secondary">{line}</Typography>
        ))}
      </Stack>
      <LatestStats view={view} />
      <Box>
        <Button size="small" aria-expanded={showTable} aria-controls={tableId} onClick={() => setShowTable(!showTable)}>
          {showTable ? 'Hide data table' : 'Show data table'}
        </Button>
        {showTable && <HistoryTable view={view} id={tableId} />}
      </Box>
    </Stack>
  );
}

function failure(error, market) {
  const status = error?.response?.status;
  const code = error?.response?.data?.detail?.code;
  if (status === 404) {
    return { severity: 'info', message: 'This publication has no point-in-time history for this theme.' };
  }
  if (status === 503) {
    return {
      severity: 'warning',
      message: `Basket history is unavailable for ${market}: ${reasonText(code).toLowerCase()}.`,
      retry: true,
    };
  }
  return { severity: 'error', message: `Could not load basket history for ${market}.`, retry: true };
}

export default function MarketHistorySection({ themeId, generationId, market }) {
  const headingId = useId();
  const [days, setDays] = useState(DEFAULT_HISTORY_WINDOW);
  const result = useQuery({
    queryKey: ['economicThemeMarketHistory', themeId, market, generationId ?? null, days],
    queryFn: () => getEconomicThemeMarketHistory(themeId, { market, days, generationId }),
    staleTime: 60_000,
  });
  const view = result.data;

  let body;
  if (result.isError) {
    const { severity, message, retry } = failure(result.error, market);
    body = (
      <Alert
        severity={severity}
        action={retry && <Button color="inherit" onClick={() => result.refetch()}>Retry</Button>}
      >
        {message}
      </Alert>
    );
  } else if (!view) {
    body = <TableSkeleton bare title={false} rows={6} columns={4} label={`Loading basket history for ${market}`} />;
  } else if (!view.series.length) {
    body = <Typography color="text.secondary">{`No chained basket history for ${market} in this window yet.`}</Typography>;
  } else {
    body = <History view={view} />;
  }

  return (
    <Box component="section" aria-labelledby={headingId}>
      <Stack spacing={1.5}>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} justifyContent="space-between" alignItems={{ sm: 'flex-start' }}>
          <Box>
            <Typography id={headingId} variant="subtitle1" component="h3" fontWeight={700}>
              Point-in-time basket history
            </Typography>
            <Typography variant="caption" color="text.secondary">
              Chained point-in-time equal-weight basket. Each publication’s members are bought in equal amounts at the
              first session after it, so every session holds the members the theme had then, unlike the
              current-members snapshot above.
            </Typography>
          </Box>
          <ToggleButtonGroup
            size="small"
            exclusive
            value={days}
            onChange={(_, next) => next && setDays(next)}
            aria-label="History window"
          >
            {HISTORY_WINDOWS.map((sessions) => (
              <ToggleButton key={sessions} value={sessions} aria-label={`${sessions} sessions`}>{`${sessions}d`}</ToggleButton>
            ))}
          </ToggleButtonGroup>
        </Stack>
        {body}
      </Stack>
    </Box>
  );
}
