import { useState } from 'react';
import { useMutation, useMutationState, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Stack,
  Tooltip,
  Typography,
  useTheme,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import RefreshIcon from '@mui/icons-material/Refresh';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip as ChartTooltip,
  XAxis,
  YAxis,
} from 'recharts';

import { getStockShortInterest, refreshStockShortInterest } from '../../api/shortInterest';
import { formatLargeNumber, formatPercent } from '../../utils/formatUtils';

const UNCONFIGURED_NOTE = 'Set FINRA_CLIENT_ID and FINRA_CLIENT_SECRET on the backend to fetch short interest from FINRA.';
const REFRESH_MUTATION_KEY = ['stockShortInterestRefresh'];
const SOURCE_LABELS = { finra: 'FINRA', fundamentals_snapshot: 'Snapshot', none: 'No data' };
const PCT_LABELS = { shares_outstanding: '% of Shares', float: '% of Float' };

const errorDetail = (error) => error?.response?.data?.detail || error?.message;
const fixed = (value, suffix = '') => (value == null ? '-' : `${value.toFixed(2)}${suffix}`);
const tickDate = (value) => value.slice(5);

function Kpi({ label, children }) {
  return (
    <Box sx={{ minWidth: 110 }}>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
      <Box sx={{ fontWeight: 600 }}>{children}</Box>
    </Box>
  );
}

function ChartBox({ title, children }) {
  return (
    <Box>
      <Typography variant="subtitle2">{title}</Typography>
      <Box sx={{ height: 200, mt: 0.5 }}>
        <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
      </Box>
    </Box>
  );
}

export default function ShortInterestAccordion({ symbol }) {
  const [expanded, setExpanded] = useState(false);
  const { palette } = useTheme();
  const queryClient = useQueryClient();
  const queryKey = ['stockShortInterest', symbol];
  const refresh = useMutation({
    mutationKey: REFRESH_MUTATION_KEY,
    mutationFn: (targetSymbol) => refreshStockShortInterest(targetSymbol),
    onMutate: async (targetSymbol) => {
      await queryClient.cancelQueries({ queryKey: ['stockShortInterest', targetSymbol] });
    },
    onSuccess: (fresh, targetSymbol) => {
      queryClient.setQueryData(['stockShortInterest', targetSymbol], fresh);
    },
  });
  const refreshStates = useMutationState({
    filters: { mutationKey: REFRESH_MUTATION_KEY },
    select: (mutation) => mutation.state,
  });
  const symbolRefreshStates = refreshStates.filter((state) => state.variables === symbol);
  const isRefreshingCurrent = symbolRefreshStates.some((state) => state.status === 'pending');
  const latestSymbolRefresh = symbolRefreshStates[symbolRefreshStates.length - 1];
  const refreshError = latestSymbolRefresh?.status === 'error' ? latestSymbolRefresh.error : null;
  // Lazy: short interest loads only once the section is opened.
  const { data, isLoading, error } = useQuery({
    queryKey,
    queryFn: () => getStockShortInterest(symbol),
    enabled: expanded && Boolean(symbol) && !isRefreshingCurrent,
    staleTime: 5 * 60_000,
  });

  const configured = Boolean(data?.finra_configured);
  const summary = data?.summary;
  const history = data?.history || [];
  const ftdHistory = data?.ftd_history || [];

  return (
    <Accordion expanded={expanded} onChange={(_, isExpanded) => setExpanded(isExpanded)}>
      <AccordionSummary expandIcon={<ExpandMoreIcon />}>
        <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
          Short Interest &amp; Fails-to-Deliver
        </Typography>
      </AccordionSummary>
      <AccordionDetails>
        {isLoading ? (
          <Box display="flex" justifyContent="center" py={2}>
            <CircularProgress size={24} />
          </Box>
        ) : error ? (
          <Alert severity="error">Failed to load short interest: {errorDetail(error)}</Alert>
        ) : data ? (
          <Stack spacing={2}>
            <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 1 }}>
              <Stack direction="row" spacing={1} alignItems="center">
                <Chip size="small" variant="outlined" label={SOURCE_LABELS[summary.source]} />
                {summary.settlement_date && (
                  <Typography variant="caption" color="text.secondary">
                    Settlement {summary.settlement_date}
                  </Typography>
                )}
              </Stack>
              <Tooltip title={configured ? 'Fetch the latest short-interest reports from FINRA' : UNCONFIGURED_NOTE}>
                <span>
                  <Button
                    size="small"
                    startIcon={isRefreshingCurrent ? <CircularProgress size={14} /> : <RefreshIcon />}
                    disabled={!configured || isRefreshingCurrent}
                    onClick={() => refresh.mutate(symbol)}
                  >
                    Refresh
                  </Button>
                </span>
              </Tooltip>
            </Box>

            {refreshError && <Alert severity="error">Refresh failed: {errorDetail(refreshError)}</Alert>}

            {summary.source === 'none' ? (
              <Typography variant="body2" color="text.secondary">
                {configured
                  ? 'No short interest stored for this symbol yet. Use Refresh to fetch it from FINRA.'
                  : UNCONFIGURED_NOTE}
              </Typography>
            ) : (
              <Stack direction="row" spacing={3} flexWrap="wrap" useFlexGap>
                <Kpi label="Short Interest">{formatLargeNumber(summary.short_interest)}</Kpi>
                <Kpi label={PCT_LABELS[summary.short_pct_basis] ?? '% Shorted'}>{fixed(summary.short_pct_shares, '%')}</Kpi>
                <Kpi label="Days to Cover">{fixed(summary.days_to_cover)}</Kpi>
                {summary.change_pct != null && (
                  <Kpi label="Change vs Prior Report">
                    {/* More shares short is bearish pressure, so a rise reads red. */}
                    <Chip
                      size="small"
                      label={formatPercent(summary.change_pct)}
                      color={summary.change_pct > 0 ? 'error' : 'success'}
                      sx={{ height: 20, fontSize: '0.75rem' }}
                    />
                  </Kpi>
                )}
              </Stack>
            )}

            {history.length >= 2 && (
              <ChartBox title="FINRA short interest (bi-monthly)">
                <AreaChart data={history}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="settlement_date" tick={{ fontSize: 10 }} tickFormatter={tickDate} />
                  <YAxis tick={{ fontSize: 10 }} tickFormatter={(value) => formatLargeNumber(value)} width={48} />
                  <ChartTooltip formatter={(value) => value.toLocaleString()} />
                  <Area
                    type="monotone"
                    dataKey="short_interest"
                    name="Short interest"
                    stroke={palette.error.main}
                    fill={palette.error.main}
                    fillOpacity={0.15}
                  />
                </AreaChart>
              </ChartBox>
            )}

            {ftdHistory.length >= 1 && (
              <ChartBox title="SEC fails-to-deliver (daily)">
                <BarChart data={ftdHistory}>
                  <CartesianGrid strokeDasharray="3 3" />
                  <XAxis dataKey="settlement_date" tick={{ fontSize: 10 }} tickFormatter={tickDate} />
                  <YAxis tick={{ fontSize: 10 }} tickFormatter={(value) => formatLargeNumber(value)} width={48} />
                  <ChartTooltip formatter={(value) => value.toLocaleString()} />
                  <Bar dataKey="quantity" name="Fails (shares)" fill={palette.warning.main} />
                </BarChart>
              </ChartBox>
            )}
          </Stack>
        ) : null}
      </AccordionDetails>
    </Accordion>
  );
}
