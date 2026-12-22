import { Box, Stack, Typography } from '@mui/material';

import SecEventRow from '../../components/Stock/SecEventRow';
import ShortInterestKpis, { Kpi } from '../../components/Stock/ShortInterestKpis';
import { formatLargeNumber } from '../../utils/formatUtils';

const SectionHeader = ({ children }) => (
  <Typography variant="caption" color="text.secondary" sx={{ fontWeight: 600, letterSpacing: 0.5 }}>
    {children}
  </Typography>
);

/** Read-only SEC 8-K events and short interest / FTD from a US static chart payload. */
export default function StaticFilingsSection({ secEvents, shortInterest }) {
  const summary = shortInterest?.summary;
  const latestFtd = shortInterest?.ftd_history?.at(-1);
  if (!secEvents?.length && !summary && !latestFtd) return null;
  const ftdKpi = latestFtd && (
    <Kpi label={`Latest FTD (${latestFtd.settlement_date})`}>{formatLargeNumber(latestFtd.quantity)}</Kpi>
  );

  return (
    <Stack spacing={1.5} data-testid="static-filings-section">
      {secEvents?.length > 0 && (
        <Box>
          <SectionHeader>RECENT SEC 8-K EVENTS</SectionHeader>
          <Stack spacing={0.75} sx={{ mt: 0.5 }}>
            {secEvents.map((event) => (
              <SecEventRow key={event.accession_number} event={event} />
            ))}
          </Stack>
        </Box>
      )}
      {(summary || latestFtd) && (
        <Box>
          <SectionHeader>
            SHORT INTEREST &amp; FTD
            {summary?.settlement_date ? ` · settled ${summary.settlement_date}` : ''}
          </SectionHeader>
          <Box sx={{ mt: 0.5 }}>
            {summary ? <ShortInterestKpis summary={summary}>{ftdKpi}</ShortInterestKpis> : ftdKpi}
          </Box>
        </Box>
      )}
    </Stack>
  );
}
