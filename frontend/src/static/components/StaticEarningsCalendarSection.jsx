import { memo, useMemo, useState } from 'react';
import {
  Alert,
  Box,
  Chip,
  Link,
  Paper,
  Stack,
  TextField,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';

import EarningsCalendarGrid from '../../components/shared/EarningsCalendarGrid';
import { toIsoDate, weekLabel } from '../../utils/earningsCalendar';

const WEEK_LABELS = ['This Week', 'Next Week'];

// home.json caps each day, so a search narrows the baked entries only.
const filterDays = (days, needle) => {
  if (!needle) return days;
  return days.map((day) => {
    const entries = day.entries.filter((entry) => (
      entry.symbol.toLowerCase().includes(needle) || (entry.name || '').toLowerCase().includes(needle)
    ));
    return { ...day, count: entries.length, entries };
  });
};

const StaticEarningsCalendarSection = ({ earningsCalendar, chartEnabledSymbols, onOpenChart }) => {
  const weeks = earningsCalendar?.weeks ?? [];
  const [weekIndex, setWeekIndex] = useState(0);
  const [search, setSearch] = useState('');
  const week = weeks[Math.min(weekIndex, weeks.length - 1)];
  const needle = search.trim().toLowerCase();
  const days = useMemo(() => (week ? filterDays(week.days, needle) : []), [week, needle]);
  const total = needle ? days.reduce((sum, day) => sum + day.count, 0) : week?.total ?? 0;
  const searchIsPartial = Boolean(needle) && week?.days.some((day) => day.count > day.entries.length);
  const chartSymbols = useMemo(
    () => days.flatMap((day) => day.entries.map((entry) => entry.symbol))
      .filter((symbol) => chartEnabledSymbols.has(symbol)),
    [chartEnabledSymbols, days],
  );

  if (!week) return null;

  const renderSymbol = (entry) => (chartEnabledSymbols.has(entry.symbol) ? (
    <Link
      component="button"
      type="button"
      underline="hover"
      onClick={() => onOpenChart(entry.symbol, chartSymbols)}
      sx={{ fontWeight: 700, fontSize: 14 }}
    >
      {entry.symbol}
    </Link>
  ) : (
    <Typography component="span" sx={{ fontWeight: 700, fontSize: 14 }}>{entry.symbol}</Typography>
  ));

  return (
    <Paper
      elevation={0}
      data-testid="static-earnings-calendar-section"
      sx={{ p: 1.5, mt: 2, border: '1px solid', borderColor: 'divider' }}
    >
      <Stack direction={{ xs: 'column', md: 'row' }} spacing={1.5} alignItems={{ md: 'center' }} sx={{ mb: 1.5 }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 600, fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
          Earnings Calendar
        </Typography>
        <ToggleButtonGroup
          exclusive
          size="small"
          aria-label="Week"
          value={weekIndex}
          onChange={(_, value) => value != null && setWeekIndex(value)}
        >
          {weeks.map((w, i) => (
            <ToggleButton key={w.week_start} value={i}>{WEEK_LABELS[i] ?? w.week_start}</ToggleButton>
          ))}
        </ToggleButtonGroup>
        <Typography variant="body2" data-testid="static-earnings-week-label">
          {weekLabel(week.week_start, week.week_end)}
        </Typography>
        <Chip size="small" color="primary" label={`${total} companies`} />
        <Box sx={{ flexGrow: 1 }} />
        <TextField
          size="small"
          label="Search ticker or name"
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          sx={{ minWidth: 220 }}
        />
      </Stack>
      {total === 0 ? (
        <Alert severity="info">No expected earnings reports for this week{needle ? ' match the search' : ''}.</Alert>
      ) : (
        <EarningsCalendarGrid days={days} today={toIsoDate(new Date())} renderSymbol={renderSymbol} />
      )}
      <Typography variant="caption" color="text.secondary" component="div" sx={{ mt: 1 }}>
        {searchIsPartial && 'Search covers the exported top reporters per day. '}
        Expected report dates from Yahoo Finance may shift — confirm with company IR.
      </Typography>
    </Paper>
  );
};

export default memo(StaticEarningsCalendarSection);
