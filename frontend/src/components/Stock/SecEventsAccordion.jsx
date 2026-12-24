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
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import RefreshIcon from '@mui/icons-material/Refresh';

import { getStockSecEvents, refreshStockSecEvents } from '../../api/secEvents';
import SecEventRow from './SecEventRow';

const UNCONFIGURED_NOTE = 'Set EXPOSURE_SEC_USER_AGENT (or SEC_EDGAR_USER_AGENT) on the backend to fetch filings from SEC EDGAR.';
const REFRESH_MUTATION_KEY = ['stockSecEventsRefresh'];

const errorDetail = (error) => error?.response?.data?.detail || error?.message;

export default function SecEventsAccordion({ symbol }) {
  const [expanded, setExpanded] = useState(false);
  const queryClient = useQueryClient();
  const queryKey = ['stockSecEvents', symbol];
  const refresh = useMutation({
    mutationKey: REFRESH_MUTATION_KEY,
    mutationFn: (targetSymbol) => refreshStockSecEvents(targetSymbol),
    onMutate: async (targetSymbol) => {
      await queryClient.cancelQueries({ queryKey: ['stockSecEvents', targetSymbol] });
    },
    onSuccess: (fresh, targetSymbol) => {
      queryClient.setQueryData(['stockSecEvents', targetSymbol], fresh);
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
  // Lazy: SEC events load only once the section is opened, keeping the page's first load fast.
  const { data, isLoading, error } = useQuery({
    queryKey,
    queryFn: () => getStockSecEvents(symbol),
    enabled: expanded && Boolean(symbol) && !isRefreshingCurrent,
    staleTime: 5 * 60_000,
  });

  const configured = Boolean(data?.configured);
  const events = data?.events || [];

  return (
    <Accordion expanded={expanded} onChange={(_, isExpanded) => setExpanded(isExpanded)}>
      <AccordionSummary expandIcon={<ExpandMoreIcon />}>
        <Typography variant="subtitle1" sx={{ fontWeight: 700 }}>
          SEC 8-K Events
        </Typography>
        {data && (
          <Chip size="small" variant="outlined" label={`${data.total}`} sx={{ ml: 2 }} />
        )}
      </AccordionSummary>
      <AccordionDetails>
        {isLoading ? (
          <Box display="flex" justifyContent="center" py={2}>
            <CircularProgress size={24} />
          </Box>
        ) : error ? (
          <Alert severity="error">Failed to load SEC events: {errorDetail(error)}</Alert>
        ) : (
          <Stack spacing={1.5}>
            <Box sx={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', gap: 1 }}>
              <Typography variant="caption" color="text.secondary">
                Material events from {symbol}&apos;s recent Form 8-K filings. Exhibit-only filings are hidden.
              </Typography>
              <Tooltip title={configured ? 'Fetch the latest 8-K filings from SEC EDGAR' : UNCONFIGURED_NOTE}>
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

            {refreshError && (
              <Alert severity="error">Refresh failed: {errorDetail(refreshError)}</Alert>
            )}

            {events.length ? (
              <Stack spacing={1}>
                {events.map((event) => (
                  <SecEventRow key={event.accession_number} event={event} />
                ))}
              </Stack>
            ) : (
              <Typography variant="body2" color="text.secondary">
                {configured
                  ? 'No 8-K events stored for this symbol yet. Use Refresh to fetch them from SEC EDGAR.'
                  : UNCONFIGURED_NOTE}
              </Typography>
            )}
          </Stack>
        )}
      </AccordionDetails>
    </Accordion>
  );
}
