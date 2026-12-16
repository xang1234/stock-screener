import { useId } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
  Divider,
  Paper,
  Stack,
  Typography,
} from '@mui/material';
import { getEconomicThemeMarketConfirmation } from '../../../api/economicThemes';
import { TableSkeleton } from '../../../components/common/LoadingSkeletons';
import { MarketSelect } from './CompanyActionBar';
import MarketHistorySection from './MarketHistorySection';
import {
  BREADTH_METRICS,
  basketCaveat,
  breadthCell,
  breadthSummary,
  confirmationSummary,
  formatSpread,
  horizonCells,
  priceVerdict,
  scanFreshness,
  signColor,
} from './marketContextModel';
import { humanize } from './researchModel';

const finite = (value) => typeof value === 'number' && Number.isFinite(value);

function Bar({ value, max, color, opacity = 1 }) {
  if (!finite(value)) return null;
  const width = (Math.abs(value) / max) * 50;
  return (
    <Box
      sx={{
        position: 'absolute',
        top: 0,
        bottom: 0,
        left: `${value < 0 ? 50 - width : 50}%`,
        width: `${Math.max(width, 0.6)}%`,
        bgcolor: color,
        opacity,
        borderRadius: 0.5,
      }}
    />
  );
}

function Horizons({ view }) {
  const entries = Object.entries(view.horizons);
  const max = Math.max(1, ...entries.flatMap(([, horizon]) => [horizon.basket_return, horizon.benchmark_return])
    .filter(finite)
    .map(Math.abs));
  return (
    <Box role="list" aria-label="Theme returns by horizon">
      {entries.map(([sessions, horizon]) => {
        const [window, basket, benchmark, relative, , priced] = horizonCells(horizon);
        const hasRelative = finite(horizon.relative_return);
        return (
          <Box
            key={sessions}
            role="listitem"
            data-testid={`horizon-${sessions}`}
            title={window}
            sx={{
              display: 'grid',
              gridTemplateColumns: { xs: '64px minmax(0, 1fr)', sm: '88px minmax(0, 1fr) 200px' },
              columnGap: 2,
              rowGap: 0.5,
              alignItems: 'center',
              py: 0.75,
            }}
          >
            <Box>
              <Typography fontWeight={700}>{`${sessions}d`}</Typography>
              <Typography variant="caption" color="text.secondary">{priced}</Typography>
            </Box>
            <Box aria-hidden sx={{ position: 'relative', height: 14 }}>
              <Box sx={{ position: 'absolute', top: -2, bottom: -2, left: '50%', width: '1px', bgcolor: 'divider' }} />
              <Box sx={{ position: 'absolute', top: 0, height: 7, left: 0, right: 0 }}>
                <Bar value={horizon.basket_return} max={max} color={signColor(horizon.basket_return)} />
              </Box>
              <Box sx={{ position: 'absolute', top: 7, height: 7, left: 0, right: 0 }}>
                <Bar value={horizon.benchmark_return} max={max} color="text.secondary" opacity={0.55} />
              </Box>
            </Box>
            <Box sx={{ gridColumn: { xs: 2, sm: 'auto' }, textAlign: { sm: 'right' } }}>
              <Typography fontWeight={700} color={hasRelative ? signColor(horizon.relative_return) : 'text.secondary'}>
                {hasRelative ? formatSpread(horizon.relative_return) : '—'}
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {hasRelative || finite(horizon.basket_return) || finite(horizon.benchmark_return)
                  ? `${basket} vs ${view.benchmark_symbol} ${benchmark}`
                  : relative}
              </Typography>
            </Box>
          </Box>
        );
      })}
    </Box>
  );
}

function Breadth({ view }) {
  const summary = breadthSummary(view);
  if (summary) return <Typography variant="body2" color="text.secondary">{summary}</Typography>;
  return (
    <Box
      component="dl"
      sx={{ display: 'grid', gridTemplateColumns: { xs: 'repeat(2, 1fr)', md: 'repeat(6, 1fr)' }, gap: 1.5, m: 0 }}
    >
      {BREADTH_METRICS.map(([key, label, format]) => {
        const cell = breadthCell(view.breadth[key], format);
        return (
          <Box key={key} data-testid={`breadth-${key}`}>
            <Typography component="dt" variant="caption" color="text.secondary">{label}</Typography>
            <Typography component="dd" fontWeight={600} sx={{ m: 0 }}>{cell.value}</Typography>
            <Typography component="dd" variant="caption" color="text.secondary" sx={{ m: 0 }}>{cell.counts}</Typography>
          </Box>
        );
      })}
    </Box>
  );
}

function PriceCheck({ view, symbols }) {
  const verdict = priceVerdict(view);
  const caveat = basketCaveat(view, symbols.length === 1 ? symbols[0] : null);
  const members = view.coverage?.market_securities;
  return (
    <Stack spacing={1.5}>
      <Typography variant="body2" color="text.secondary">{confirmationSummary(view)}</Typography>
      {verdict && (
        <Stack direction="row" spacing={1} alignItems="center" useFlexGap flexWrap="wrap">
          <Chip size="small" color={verdict.color} label={verdict.label} />
          <Typography variant="body2" color="text.secondary">{verdict.rule}</Typography>
        </Stack>
      )}
      <Horizons view={view} />
      <Stack direction="row" spacing={2} sx={{ typography: 'caption', color: 'text.secondary' }}>
        <Stack direction="row" spacing={0.5} alignItems="center">
          <Box sx={{ width: 10, height: 10, borderRadius: 0.5, bgcolor: 'success.main' }} />
          <span>Theme basket (equal weight)</span>
        </Stack>
        <Stack direction="row" spacing={0.5} alignItems="center">
          <Box sx={{ width: 10, height: 10, borderRadius: 0.5, bgcolor: 'text.secondary', opacity: 0.55 }} />
          <span>{view.benchmark_symbol}</span>
        </Stack>
      </Stack>
      {caveat && <Alert severity="warning">{caveat}</Alert>}
      <Breadth view={view} />
      <Typography variant="caption" color="text.secondary">
        {view.methodology === 'current_constituents_snapshot'
          ? `Current-members snapshot: today’s ${finite(members) ? `${members} ` : ''}${view.market} members replayed over `
            + 'past sessions, not the members the theme had on those dates.'
          : `Method: ${humanize(view.methodology)}.`}
      </Typography>
    </Stack>
  );
}

function ScanPill({ scan }) {
  if (!scan) return <Chip size="small" variant="outlined" label="No completed scan" />;
  const freshness = scanFreshness(scan);
  return (
    <Chip
      size="small"
      variant="outlined"
      color={freshness?.severity ?? 'default'}
      label={freshness?.label ?? `Scan ${scan.as_of_date ?? 'date unknown'} · current`}
    />
  );
}

export default function MarketConfirmationSection({ themeId, generationId, markets, market, symbols = [], onMarketChange }) {
  const headingId = useId();
  const result = useQuery({
    queryKey: ['economicThemeMarketConfirmation', themeId, generationId, market],
    queryFn: () => getEconomicThemeMarketConfirmation(themeId, { market, generationId }),
    enabled: Boolean(market),
    staleTime: 60_000,
  });
  const view = result.data?.market === market ? result.data : null;

  let body;
  if (!market) {
    body = <Typography color="text.secondary">No market enabled here has companies in this theme.</Typography>;
  } else if (result.isError) {
    body = (
      <Alert severity="error" action={<Button color="inherit" onClick={() => result.refetch()}>Retry</Button>}>
        Could not load the price check for {market}.
      </Alert>
    );
  } else if (!view) {
    body = <TableSkeleton bare title={false} rows={3} columns={3} label={`Loading the price check for ${market}`} />;
  } else {
    body = <PriceCheck view={view} symbols={symbols} />;
  }

  return (
    <Paper variant="outlined" component="section" aria-labelledby={headingId} sx={{ p: 2 }}>
      <Stack spacing={1.5}>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} justifyContent="space-between" alignItems={{ sm: 'center' }}>
          <Box>
            <Typography id={headingId} variant="h6" component="h2">Price check</Typography>
            {view && (
              <Typography variant="caption" color="text.secondary">
                {`${view.market} basket vs ${view.benchmark_symbol}`}
              </Typography>
            )}
          </Box>
          <Stack direction="row" spacing={1} alignItems="center" useFlexGap flexWrap="wrap">
            {view && <ScanPill scan={view.scan} />}
            {markets.length > 0 && <MarketSelect markets={markets} market={market} onChange={onMarketChange} />}
          </Stack>
        </Stack>
        {body}
        {market && (
          <>
            <Divider />
            <MarketHistorySection themeId={themeId} generationId={generationId} market={market} />
          </>
        )}
      </Stack>
    </Paper>
  );
}
