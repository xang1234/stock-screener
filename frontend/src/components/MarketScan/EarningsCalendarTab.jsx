import { useEffect, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  ButtonGroup,
  Chip,
  MenuItem,
  Paper,
  Skeleton,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';

import { getWeeklyEarningsCalendar } from '../../api/earningsCalendar';
import { getWatchlists } from '../../api/userWatchlists';
import { useMarket } from '../../contexts/MarketContext';
import EarningsCalendarGrid from '../shared/EarningsCalendarGrid';
import { EARNINGS_GRID_COLUMNS, toIsoDate, weekLabel } from '../../utils/earningsCalendar';

const ALL_MARKETS = 'ALL';
const SEARCH_DEBOUNCE_MS = 250;

// The server snaps any date to its Mon-Fri week, so the tab only shifts by whole weeks.
const weekAnchor = (offset) => {
  const date = new Date();
  date.setDate(date.getDate() + offset * 7);
  return toIsoDate(date);
};

const scopeParams = (scope) => {
  if (scope === 'watchlists') return { watchlists_only: true };
  if (scope !== 'all') return { watchlist_id: Number(scope) };
  return {};
};

function EarningsCalendarTab() {
  const { selectedMarket } = useMarket();
  const currentMarket = selectedMarket || 'US';
  const [weekOffset, setWeekOffset] = useState(0);
  const [scope, setScope] = useState('all');
  const [allMarkets, setAllMarkets] = useState(false);
  const [searchInput, setSearchInput] = useState('');
  const [search, setSearch] = useState('');

  useEffect(() => {
    const timer = setTimeout(() => setSearch(searchInput.trim()), SEARCH_DEBOUNCE_MS);
    return () => clearTimeout(timer);
  }, [searchInput]);

  const { data: watchlistData } = useQuery({
    queryKey: ['userWatchlists'],
    queryFn: getWatchlists,
    staleTime: 60_000,
  });
  const watchlists = watchlistData?.watchlists ?? [];

  const params = {
    week_start: weekAnchor(weekOffset),
    market: allMarkets ? ALL_MARKETS : currentMarket,
    ...scopeParams(scope),
    ...(search ? { search } : {}),
  };
  const { data, isLoading, isPlaceholderData, error } = useQuery({
    queryKey: ['earningsCalendar', params],
    queryFn: () => getWeeklyEarningsCalendar(params),
    staleTime: 5 * 60_000,
    placeholderData: keepPreviousData,
  });

  return (
    <Stack spacing={2} sx={{ height: '100%', overflowY: 'auto', p: 1 }}>
      <Paper sx={{ p: 2 }}>
        <Stack spacing={1.5}>
          <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5} alignItems={{ md: 'center' }}>
            <Typography variant="h5" sx={{ fontWeight: 700 }}>Earnings Calendar</Typography>
            <ButtonGroup size="small" variant="outlined">
              {/* Past weeks are incomplete: reported dates drop out of next_earnings_date. */}
              <Button onClick={() => setWeekOffset((w) => w - 1)} disabled={weekOffset <= 0}>
                Previous Week
              </Button>
              <Button onClick={() => setWeekOffset(0)} disabled={weekOffset === 0}>This Week</Button>
              <Button onClick={() => setWeekOffset((w) => w + 1)}>Next Week</Button>
            </ButtonGroup>
            {data && (
              <Typography variant="subtitle1" data-testid="earnings-week-label">
                {weekLabel(data.week_start, data.week_end)}
              </Typography>
            )}
            {data && <Chip size="small" color="primary" label={`${data.total} companies`} />}
          </Stack>
          <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5} alignItems={{ md: 'center' }}>
            <TextField
              select
              size="small"
              label="Scope"
              value={scope}
              onChange={(event) => setScope(event.target.value)}
              sx={{ minWidth: 200 }}
            >
              <MenuItem value="all">All stocks</MenuItem>
              <MenuItem value="watchlists">All watchlists</MenuItem>
              {watchlists.map((list) => (
                <MenuItem key={list.id} value={String(list.id)}>{list.name}</MenuItem>
              ))}
            </TextField>
            <TextField
              size="small"
              label="Search ticker or name"
              value={searchInput}
              onChange={(event) => setSearchInput(event.target.value)}
              sx={{ minWidth: 220 }}
            />
            <ToggleButtonGroup
              exclusive
              size="small"
              aria-label="Market"
              value={allMarkets ? ALL_MARKETS : currentMarket}
              onChange={(_, value) => value && setAllMarkets(value === ALL_MARKETS)}
            >
              <ToggleButton value={currentMarket}>{currentMarket}</ToggleButton>
              <ToggleButton value={ALL_MARKETS}>All markets</ToggleButton>
            </ToggleButtonGroup>
          </Stack>
        </Stack>
      </Paper>

      {error && <Alert severity="error">Failed to load earnings calendar: {error.message}</Alert>}

      {isLoading && !data && (
        <Box sx={{ display: 'grid', gridTemplateColumns: EARNINGS_GRID_COLUMNS, gap: 1.5 }} data-testid="earnings-loading">
          {Array.from({ length: 5 }, (_, i) => <Skeleton key={i} variant="rounded" height={240} />)}
        </Box>
      )}

      {data && data.total === 0 && (
        <Alert severity="info">No expected earnings reports for this week with the current filters.</Alert>
      )}

      {data && data.total > 0 && (
        <Box sx={{ opacity: isPlaceholderData ? 0.55 : 1, transition: 'opacity 120ms' }} aria-busy={isPlaceholderData}>
          <EarningsCalendarGrid days={data.days} showMarket={data.market == null} today={toIsoDate(new Date())} />
        </Box>
      )}

      <Typography variant="caption" color="text.secondary">
        Expected report dates from Yahoo Finance may shift — confirm with company IR.
      </Typography>
    </Stack>
  );
}

export default EarningsCalendarTab;
