import { useEffect, useState } from 'react';
import { Link as RouterLink } from 'react-router-dom';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  ButtonGroup,
  Chip,
  Link,
  MenuItem,
  Paper,
  Skeleton,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';

import { getWeeklyEarningsCalendar } from '../api/earningsCalendar';
import { getWatchlists } from '../api/userWatchlists';
import MarketBadge from '../components/Scan/MarketBadge';
import { useMarket } from '../contexts/MarketContext';
import { resolveMarketCapDisplay } from '../utils/marketCapUtils';

const ALL_MARKETS = 'ALL';
const SEARCH_DEBOUNCE_MS = 250;
const GRID_COLUMNS = { xs: '1fr', md: 'repeat(5, minmax(0, 1fr))' };

const toIsoDate = (date) => {
  const pad = (n) => String(n).padStart(2, '0');
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())}`;
};

// The server snaps any date to its Mon-Fri week, so the page only shifts by whole weeks.
const weekAnchor = (offset) => {
  const date = new Date();
  date.setDate(date.getDate() + offset * 7);
  return toIsoDate(date);
};

const utcDate = (iso) => new Date(`${iso}T00:00:00Z`);
const shortDate = (iso) => utcDate(iso).toLocaleDateString('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
const weekLabel = (start, end) => `${shortDate(start)} – ${shortDate(end)}, ${utcDate(end).getUTCFullYear()}`;

const scopeParams = (scope) => {
  if (scope === 'watchlists') return { watchlists_only: true };
  if (scope !== 'all') return { watchlist_id: Number(scope) };
  return {};
};

function EntryCard({ entry, showMarket }) {
  const marketCap = resolveMarketCapDisplay(entry, null, { preferUsd: showMarket });
  const surprise = entry.last_surprise_pct;
  return (
    <Paper variant="outlined" sx={{ p: 1 }} data-testid={`earnings-entry-${entry.symbol}`}>
      <Stack direction="row" alignItems="center" spacing={0.5} sx={{ minWidth: 0 }}>
        <Link
          component={RouterLink}
          to={`/stocks/${encodeURIComponent(entry.symbol)}`}
          underline="hover"
          sx={{ fontWeight: 700, fontSize: 14 }}
        >
          {entry.symbol}
        </Link>
        {showMarket && <MarketBadge market={entry.market} />}
        <Box sx={{ flexGrow: 1 }} />
        <Typography variant="caption" color="text.secondary" title={marketCap.label}>
          {marketCap.formattedValue}
        </Typography>
      </Stack>
      <Typography variant="caption" color="text.secondary" noWrap component="div" title={entry.name ?? ''}>
        {entry.name || '—'}
      </Typography>
      <Stack direction="row" spacing={0.5} useFlexGap flexWrap="wrap" sx={{ mt: 0.5 }}>
        {entry.eps_next_q != null && (
          <Chip size="small" variant="outlined" label={`Est. EPS ${entry.eps_next_q.toFixed(2)}`} />
        )}
        {surprise != null && (
          <Chip
            size="small"
            variant="outlined"
            color={surprise >= 0 ? 'success' : 'error'}
            label={`Last ${surprise >= 0 ? '+' : ''}${surprise.toFixed(1)}%`}
            title="Last reported EPS surprise"
          />
        )}
        {entry.watchlist_names.map((name) => (
          <Chip key={name} size="small" color="primary" label={name} />
        ))}
      </Stack>
    </Paper>
  );
}

function DayColumn({ day, showMarket, isToday }) {
  const hidden = day.count - day.entries.length;
  return (
    <Paper
      variant="outlined"
      data-testid={`earnings-day-${day.weekday}`}
      sx={{ p: 1, minWidth: 0, borderColor: isToday ? 'primary.main' : undefined }}
    >
      <Stack direction="row" alignItems="baseline" spacing={1} sx={{ mb: 1 }}>
        <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>{day.weekday}</Typography>
        <Typography variant="h6" component="span">{utcDate(day.date).getUTCDate()}</Typography>
        <Box sx={{ flexGrow: 1 }} />
        <Chip size="small" label={day.count} aria-label={`${day.count} reporting`} />
      </Stack>
      <Stack spacing={1}>
        {day.entries.map((entry) => (
          <EntryCard key={entry.symbol} entry={entry} showMarket={showMarket} />
        ))}
        {day.count === 0 && (
          <Typography variant="caption" color="text.secondary">No reports</Typography>
        )}
        {hidden > 0 && (
          <Typography variant="caption" color="text.secondary">+{hidden} more</Typography>
        )}
      </Stack>
    </Paper>
  );
}

function EarningsCalendarPage() {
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
  const { data, isLoading, error } = useQuery({
    queryKey: ['earningsCalendar', params],
    queryFn: () => getWeeklyEarningsCalendar(params),
    staleTime: 5 * 60_000,
    placeholderData: keepPreviousData,
  });
  const today = toIsoDate(new Date());

  return (
    <Stack spacing={2}>
      <Paper sx={{ p: 2 }}>
        <Stack spacing={1.5}>
          <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5} alignItems={{ md: 'center' }}>
            <Typography variant="h5" sx={{ fontWeight: 700 }}>Earnings Calendar</Typography>
            <ButtonGroup size="small" variant="outlined">
              <Button onClick={() => setWeekOffset((w) => w - 1)}>Previous Week</Button>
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
        <Box sx={{ display: 'grid', gridTemplateColumns: GRID_COLUMNS, gap: 1.5 }} data-testid="earnings-loading">
          {Array.from({ length: 5 }, (_, i) => <Skeleton key={i} variant="rounded" height={240} />)}
        </Box>
      )}

      {data && data.total === 0 && (
        <Alert severity="info">No expected earnings reports for this week with the current filters.</Alert>
      )}

      {data && data.total > 0 && (
        <Box sx={{ display: 'grid', gridTemplateColumns: GRID_COLUMNS, gap: 1.5 }}>
          {data.days.map((day) => (
            <DayColumn key={day.date} day={day} showMarket={allMarkets} isToday={day.date === today} />
          ))}
        </Box>
      )}

      <Typography variant="caption" color="text.secondary">
        Expected report dates from Yahoo Finance may shift — confirm with company IR.
      </Typography>
    </Stack>
  );
}

export default EarningsCalendarPage;
