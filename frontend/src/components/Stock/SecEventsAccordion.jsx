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
  Link,
  Stack,
  Tooltip,
  Typography,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import RefreshIcon from '@mui/icons-material/Refresh';

import { getStockSecEvents, refreshStockSecEvents } from '../../api/secEvents';

const EVENT_COLORS = {
  bankruptcy: 'error',
  delisting: 'error',
  restatement: 'error',
  auditor_change: 'warning',
  officer_change: 'warning',
  m_and_a: 'info',
  guidance_update: 'primary',
  material_agreement: 'secondary',
};

const UNCONFIGURED_NOTE = 'Set EXPOSURE_SEC_USER_AGENT (or SEC_EDGAR_USER_AGENT) on the backend to fetch filings from SEC EDGAR.';
const REFRESH_MUTATION_KEY = ['stockSecEventsRefresh'];

const errorDetail = (error) => error?.response?.data?.detail || error?.message;

function SecEventRow({ event }) {
  return (
    <Box sx={{ border: 1, borderColor: 'divider', borderRadius: 1, p: 1 }}>
      <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
        <Typography variant="body2" sx={{ fontWeight: 600, minWidth: 88 }}>
          {event.filed_date}
        </Typography>
        <Chip
          size="small"
          label={event.primary_label}
          color={EVENT_COLORS[event.primary_event_type] || 'default'}
          sx={{ height: 20, fontSize: '0.7rem' }}
        />
        {event.form !== '8-K' && (
          <Chip size="small" variant="outlined" label={event.form} sx={{ height: 18, fontSize: '0.65rem' }} />
        )}
        {event.item_codes.map((code) => (
          <Chip
            key={code}
            size="small"
            variant="outlined"
            label={`Item ${code}`}
            sx={{ height: 18, fontSize: '0.65rem' }}
          />
        ))}
        <Link
          href={event.filing_url}
          target="_blank"
          rel="noopener noreferrer"
          underline="hover"
          variant="caption"
          sx={{ ml: 'auto' }}
        >
          View filing
        </Link>
      </Stack>
    </Box>
  );
}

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
