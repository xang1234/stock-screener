import { Box, Stack, Typography } from '@mui/material';
import { formatPublishedAt } from '../catalog/economicCatalogModel';

export default function OverviewSection({ theme }) {
  const evidence = theme.evidence ?? {};
  const latestSignal = formatPublishedAt(evidence.latest_signal_at);
  const counts = [
    ['Direct observations', evidence.direct_observation_count],
    ['Derived observations', evidence.derived_observation_count],
    ['Independent source families', evidence.source_family_count],
    ['Developments', evidence.development_count],
    ['Signals', evidence.signal_count],
  ];
  return (
    <Stack spacing={2}>
      <Box>
        <Typography variant="h6" component="h2">Definition</Typography>
        <Typography>{theme.definition || 'Definition unavailable.'}</Typography>
      </Box>
      <Box>
        <Typography variant="h6" component="h2">Economic mechanism</Typography>
        <Typography>{theme.mechanism || 'Mechanism unavailable.'}</Typography>
      </Box>
      <Box>
        <Typography variant="h6" component="h2">Evidence breadth</Typography>
        <Box
          component="dl"
          sx={{ display: 'grid', gridTemplateColumns: 'max-content auto', columnGap: 2, rowGap: 0.5, my: 1 }}
        >
          {counts.map(([label, value]) => (
            <Box key={label} sx={{ display: 'contents' }}>
              <Typography component="dt" color="text.secondary">{label}</Typography>
              <Typography component="dd" sx={{ m: 0 }}>{value ?? 'Unavailable'}</Typography>
            </Box>
          ))}
        </Box>
        <Typography variant="body2" color="text.secondary">
          {latestSignal ? `Latest signal ${latestSignal}` : 'No dated signal published.'}
        </Typography>
      </Box>
    </Stack>
  );
}
