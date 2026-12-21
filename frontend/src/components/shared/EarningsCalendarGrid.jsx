import { Link as RouterLink } from 'react-router-dom';
import { Box, Chip, Link, Paper, Stack, Typography } from '@mui/material';

import MarketBadge from '../Scan/MarketBadge';
import { resolveMarketCapDisplay } from '../../utils/marketCapUtils';
import { EARNINGS_GRID_COLUMNS, utcDate } from '../../utils/earningsCalendar';

const SYMBOL_SX = { fontWeight: 700, fontSize: 14 };

const stockLink = (entry) => (
  <Link
    component={RouterLink}
    to={`/stocks/${encodeURIComponent(entry.symbol)}`}
    underline="hover"
    sx={SYMBOL_SX}
  >
    {entry.symbol}
  </Link>
);

function EntryCard({ entry, showMarket, renderSymbol }) {
  const marketCap = resolveMarketCapDisplay(entry, null, { preferUsd: showMarket });
  const surprise = entry.last_surprise_pct;
  return (
    <Paper variant="outlined" sx={{ p: 1 }} data-testid={`earnings-entry-${entry.symbol}`}>
      <Stack direction="row" alignItems="center" spacing={0.5} sx={{ minWidth: 0 }}>
        {renderSymbol(entry)}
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
        {(entry.watchlist_names ?? []).map((name) => (
          <Chip key={name} size="small" color="primary" label={name} />
        ))}
      </Stack>
    </Paper>
  );
}

function DayColumn({ day, showMarket, isToday, renderSymbol }) {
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
          <EntryCard key={entry.symbol} entry={entry} showMarket={showMarket} renderSymbol={renderSymbol} />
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

/** Mon–Fri earnings grid; `days` is the calendar API's (or home.json's) day list. */
function EarningsCalendarGrid({ days, today, showMarket = false, renderSymbol = stockLink }) {
  return (
    <Box sx={{ display: 'grid', gridTemplateColumns: EARNINGS_GRID_COLUMNS, gap: 1.5 }}>
      {days.map((day) => (
        <DayColumn
          key={day.date}
          day={day}
          showMarket={showMarket}
          isToday={day.date === today}
          renderSymbol={renderSymbol}
        />
      ))}
    </Box>
  );
}

export default EarningsCalendarGrid;
