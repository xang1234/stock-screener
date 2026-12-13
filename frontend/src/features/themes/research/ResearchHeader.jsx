import { Box, Chip, Grid, Paper, Stack, Typography } from '@mui/material';
import { METRICS, formatPublishedAt, presentRanking } from '../catalog/economicCatalogModel';
import RankingValue from '../catalog/RankingValue';
import { humanize } from './researchModel';

export default function ResearchHeader({ detail }) {
  const { theme } = detail;
  const publishedAt = formatPublishedAt(detail.published_at);
  return (
    <Box component="header" sx={{ mb: 2 }}>
      <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
        <Typography variant="h4" component="h1">{theme.display_name || 'Unnamed theme'}</Typography>
        <Chip size="small" variant="outlined" label={theme.lifecycle || 'Lifecycle unavailable'} />
      </Stack>
      {theme.aliases?.length > 0 && (
        <Typography color="text.secondary">Also known as {theme.aliases.join(', ')}</Typography>
      )}
      <Typography variant="body2" color="text.secondary">
        {publishedAt ? `Published ${publishedAt}` : 'Publication time unavailable'}
        {' · ranks are global across markets'}
      </Typography>
      {theme.facets?.length > 0 && (
        <Stack direction="row" spacing={1} useFlexGap flexWrap="wrap" sx={{ mt: 1 }}>
          {theme.facets.map((facet) => (
            <Chip
              key={`${facet.dimension}:${facet.value}`}
              size="small"
              label={`${humanize(facet.dimension)}: ${facet.display_value || facet.value}`}
            />
          ))}
        </Stack>
      )}
      <Grid container spacing={1.5} sx={{ mt: 1 }}>
        {METRICS.map((metric) => (
          <Grid item xs={6} sm={4} md key={metric.key}>
            <Paper variant="outlined" sx={{ p: 1.5, height: '100%' }} data-testid={`ranking-${metric.key}`}>
              <Typography variant="caption" color="text.secondary" component="div">
                {metric.label}
              </Typography>
              <RankingValue
                metric={metric}
                ranking={presentRanking(theme.rankings?.[metric.key], detail.ranking_cohorts?.[metric.key])}
              />
            </Paper>
          </Grid>
        ))}
      </Grid>
    </Box>
  );
}
