import { Box, Tooltip, Typography } from '@mui/material';

/** One presented ranking. `compact` shows the percentile alone, as channel columns do. */
export default function RankingValue({ metric, ranking, compact = false }) {
  const caption = [ranking.percentile, ranking.cohort].filter(Boolean).join(' · ');
  return (
    <Tooltip describeChild title={`${metric.label}: ${metric.description} ${ranking.detail}`}>
      <Box component="span" sx={{ display: 'inline-flex', flexDirection: 'column' }}>
        <Typography component="span" variant="body2" fontWeight={700}>
          {compact ? ranking.percentile ?? ranking.label : ranking.label}
        </Typography>
        {!compact && caption && (
          <Typography component="span" variant="caption" color="text.secondary">
            {caption}
          </Typography>
        )}
      </Box>
    </Tooltip>
  );
}
