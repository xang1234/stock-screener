import { useId } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Chip,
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
import { getEconomicThemeMarketConfirmation } from '../../../api/economicThemes';
import { TableSkeleton } from '../../../components/common/LoadingSkeletons';
import { MarketSelect } from './CompanyActionBar';
import { BREADTH_METRICS, breadthCell, confirmationSummary, horizonCells, scanFreshness } from './marketContextModel';
import { humanize } from './researchModel';

function Confirmation({ view }) {
  const freshness = view.scan && scanFreshness(view.scan);
  const benchmark = view.benchmark_symbol;
  const columns = ['Horizon', 'Window', 'Equal-weight basket', benchmark, `Relative to ${benchmark}`, 'Top contributor share', 'Priced'];
  return (
    <Stack spacing={1.5}>
      <Typography variant="body2" color="text.secondary">
        {view.methodology === 'current_constituents_snapshot'
          ? `Current constituents snapshot: these figures use the companies this theme lists today in ${view.market}, `
            + 'not the companies it held on past dates.'
          : `Method: ${humanize(view.methodology)}.`}
      </Typography>
      <Stack direction="row" spacing={1} alignItems="center" useFlexGap flexWrap="wrap">
        <Typography variant="body2">{confirmationSummary(view)}</Typography>
        {freshness && <Chip size="small" variant="outlined" color={freshness.severity} label={freshness.label} />}
      </Stack>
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
      <TableContainer>
        <Table size="small" aria-label="Theme returns by horizon">
          <TableHead>
            <TableRow>
              {columns.map((label) => <TableCell key={label}>{label}</TableCell>)}
            </TableRow>
          </TableHead>
          <TableBody>
            {Object.entries(view.horizons).map(([sessions, horizon]) => (
              <TableRow key={sessions}>
                <TableCell component="th" scope="row">{`${sessions} sessions`}</TableCell>
                {horizonCells(horizon).map((cell, column) => <TableCell key={column}>{cell}</TableCell>)}
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
    </Stack>
  );
}

export default function MarketConfirmationSection({ themeId, generationId, markets, market, onMarketChange }) {
  const headingId = useId();
  const result = useQuery({
    queryKey: ['economicThemeMarketConfirmation', themeId, generationId, market],
    queryFn: () => getEconomicThemeMarketConfirmation(themeId, { market, generationId }),
    enabled: Boolean(market),
    staleTime: 60_000,
  });

  let body;
  if (!market) {
    body = <Typography color="text.secondary">No market enabled here has companies in this theme.</Typography>;
  } else if (result.isError) {
    body = (
      <Alert severity="error" action={<Button color="inherit" onClick={() => result.refetch()}>Retry</Button>}>
        Could not load market confirmation for {market}.
      </Alert>
    );
  } else if (!result.data || result.data.market !== market) {
    body = <TableSkeleton bare title={false} rows={3} columns={7} label={`Loading market confirmation for ${market}`} />;
  } else {
    body = <Confirmation view={result.data} />;
  }

  return (
    <Paper variant="outlined" component="section" aria-labelledby={headingId} sx={{ p: 1.5 }}>
      <Stack spacing={1.5}>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1.5} justifyContent="space-between" alignItems={{ sm: 'center' }}>
          <Typography id={headingId} variant="h6" component="h2">Market confirmation</Typography>
          {markets.length > 0 && <MarketSelect markets={markets} market={market} onChange={onMarketChange} />}
        </Stack>
        {body}
      </Stack>
    </Paper>
  );
}
