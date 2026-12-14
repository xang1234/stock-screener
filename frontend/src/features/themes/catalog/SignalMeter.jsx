import { Box, Stack, Typography } from '@mui/material';
import { alpha } from '@mui/material/styles';
import { channelDots } from './economicCatalogModel';

export default function SignalMeter({ label, ranking }) {
  if (!ranking?.ranked) return null;
  return (
    <Box sx={{ minWidth: 0 }}>
      <Stack direction="row" justifyContent="space-between" spacing={1}>
        <Typography variant="caption" color="text.secondary" noWrap>{label}</Typography>
        <Typography variant="caption" fontWeight={700} noWrap>{Math.round(ranking.percentile)} pct</Typography>
      </Stack>
      <Box aria-hidden sx={{ height: 6, borderRadius: 3, bgcolor: 'action.hover', overflow: 'hidden' }}>
        <Box
          sx={{
            width: `${Math.min(100, Math.max(2, ranking.percentile))}%`,
            height: '100%',
            bgcolor: 'primary.main',
          }}
        />
      </Box>
    </Box>
  );
}

export function ChannelDots({ row }) {
  const dots = channelDots(row);
  return (
    <Stack
      direction="row"
      spacing={0.5}
      role="img"
      aria-label={`Signal types: ${dots.map((dot) => dot.title).join('; ')}`}
    >
      {dots.map((dot) => (
        <Box
          key={dot.key}
          component="span"
          title={dot.title}
          sx={{
            width: 18,
            height: 18,
            borderRadius: '50%',
            display: 'inline-flex',
            alignItems: 'center',
            justifyContent: 'center',
            fontSize: 10,
            fontWeight: 700,
            ...(dot.ranked
              ? { bgcolor: (theme) => alpha(theme.palette.primary.main, dot.opacity), color: 'primary.contrastText' }
              : { border: '1px dashed', borderColor: 'text.disabled', color: 'text.disabled' }),
          }}
        >
          {dot.letter}
        </Box>
      ))}
    </Stack>
  );
}
