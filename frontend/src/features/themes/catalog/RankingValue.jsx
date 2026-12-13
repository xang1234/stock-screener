import { Box, Tooltip, Typography } from '@mui/material';

export default function RankingValue({ metric, ranking, compact = false, focusable = true }) {
  const caption = [ranking.percentile, ranking.cohort].filter(Boolean).join(' · ');
  const explainable = ranking.state !== 'ranked' && Boolean(ranking.detail);
  const isFocusable = focusable && explainable;
  const showCaption = (!compact && Boolean(caption || explainable)) || (!isFocusable && explainable);
  const tooltipTitle = `${metric.label}: ${metric.description}${ranking.detail ? ` ${ranking.detail}` : ''}`;
  return (
    <Tooltip describeChild title={tooltipTitle}>
      <Box
        component="span"
        tabIndex={isFocusable ? 0 : undefined}
        sx={{
          display: 'inline-flex',
          flexDirection: 'column',
          ...(isFocusable ? {
            borderRadius: 0.5,
            '&:focus-visible': {
              outline: '2px solid',
              outlineColor: 'primary.main',
              outlineOffset: 2,
            },
          } : {}),
        }}
      >
        <Typography component="span" variant="body2" fontWeight={700}>
          {compact ? ranking.percentile ?? ranking.label : ranking.label}
        </Typography>
        {showCaption && (
          <Typography component="span" variant="caption" color="text.secondary">
            {caption || ranking.detail}
          </Typography>
        )}
      </Box>
    </Tooltip>
  );
}
