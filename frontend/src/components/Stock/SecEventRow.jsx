import { Box, Chip, Link, Stack, Typography } from '@mui/material';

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

export default function SecEventRow({ event }) {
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
