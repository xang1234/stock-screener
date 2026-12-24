import { Box, Chip, Stack, Typography } from '@mui/material';

import { formatLargeNumber, formatPercent } from '../../utils/formatUtils';

const PCT_LABELS = { shares_outstanding: '% of Shares', float: '% of Float' };

const fixed = (value, suffix = '') => (value == null ? '-' : `${value.toFixed(2)}${suffix}`);

export function Kpi({ label, children }) {
  return (
    <Box sx={{ minWidth: 110 }}>
      <Typography variant="caption" color="text.secondary">{label}</Typography>
      <Box sx={{ fontWeight: 600 }}>{children}</Box>
    </Box>
  );
}

export default function ShortInterestKpis({ summary, children }) {
  return (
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
      {children}
    </Stack>
  );
}
