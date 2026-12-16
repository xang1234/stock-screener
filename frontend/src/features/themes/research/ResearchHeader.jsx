import { Box, Chip, Stack, Typography } from '@mui/material';
import {
  formatPublishedAt,
  formatRank,
  isNewTheme,
  rankingsOf,
  signalScorecard,
} from '../catalog/economicCatalogModel';
import { ThemeBadges } from '../catalog/ThemeRow';
import FollowButton from '../following/FollowButton';
import { humanize } from './researchModel';

// `follow` ({ market }) offers following; null where it is not offered.
export default function ResearchHeader({ detail, follow = null }) {
  const { theme } = detail;
  const publishedAt = formatPublishedAt(detail.published_at);
  const { ranked } = signalScorecard(rankingsOf(theme, detail.ranking_cohorts));
  const meta = [
    theme.lifecycle ? `${humanize(theme.lifecycle)} theme` : 'Lifecycle unavailable',
    publishedAt ? `Published ${publishedAt}` : 'Publication time unavailable',
    'ranks are global across markets',
  ];
  return (
    <Box component="header" sx={{ mb: 2 }}>
      <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
        <Typography variant="h4" component="h1">{theme.display_name || 'Unnamed theme'}</Typography>
        <ThemeBadges lifecycle={theme.lifecycle} isNew={isNewTheme(theme, detail.published_at)} />
        {follow && (
          <FollowButton
            themeId={follow.themeId ?? detail.economic_theme_id}
            name={follow.name ?? theme.display_name}
            market={follow.market}
            generationId={detail.generation_id}
            publishedAt={detail.published_at}
            lastSeenThemeId={follow.lastSeenThemeId}
            mergedFrom={follow.mergedFrom}
            surface="detail"
          />
        )}
      </Stack>
      {theme.aliases?.length > 0 && (
        <Typography color="text.secondary">Also known as {theme.aliases.join(', ')}</Typography>
      )}
      <Stack direction="row" spacing={1} useFlexGap flexWrap="wrap" sx={{ mt: 1 }} data-testid="rank-chips">
        {ranked.length > 0
          ? ranked.map(({ metric, ranking }) => (
            <Chip key={metric.key} color="primary" variant="outlined" label={`${metric.label} ${formatRank(ranking)}`} />
          ))
          : <Chip variant="outlined" label="Early mention · not ranked in any lens" />}
        {(theme.facets ?? []).slice(0, 4).map((facet) => (
          <Chip
            key={`${facet.dimension}:${facet.value}`}
            size="small"
            label={`${humanize(facet.dimension)}: ${facet.display_value || facet.value}`}
          />
        ))}
      </Stack>
      <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>{meta.join(' · ')}</Typography>
    </Box>
  );
}
