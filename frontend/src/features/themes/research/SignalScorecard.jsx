import { useId } from 'react';
import { useQuery } from '@tanstack/react-query';
import { Box, Paper, Stack, Typography } from '@mui/material';
import { getEconomicThemeHistory } from '../../../api/economicThemes';
import {
  formatRank,
  formatShortDate,
  leadLens,
  lensOf,
  plural,
  rankingsOf,
  signalScorecard,
} from '../catalog/economicCatalogModel';
import SignalMeter from '../catalog/SignalMeter';
import { rankHistory } from './researchModel';

const HISTORY_DAYS = 30;
const MAX_HISTORY_PAGES = 10;

async function fetchFullHistory(themeId, asOf) {
  const first = await getEconomicThemeHistory(themeId, { days: HISTORY_DAYS, asOf });
  const generations = [...(first?.generations ?? [])];
  const gaps = [...(first?.gaps ?? [])];
  let cursor = first?.has_more ? first.next_cursor : null;
  let pages = 1;
  while (cursor && pages < MAX_HISTORY_PAGES) {
    const next = await getEconomicThemeHistory(themeId, { days: HISTORY_DAYS, asOf, cursor });
    generations.push(...(next?.generations ?? []));
    gaps.push(...(next?.gaps ?? []));
    cursor = next?.has_more ? next.next_cursor : null;
    pages += 1;
  }
  return { ...first, generations, gaps, truncated: Boolean(cursor) };
}

function Sparkline({ points }) {
  const x = (index) => (points.length > 1 ? (index / (points.length - 1)) * 100 : 50);
  const segments = [[]];
  points.forEach((percentile, index) => {
    if (percentile == null) segments.push([]);
    else segments.at(-1).push(`${x(index)},${30 - (percentile / 100) * 26}`);
  });
  return (
    <Box
      component="svg"
      viewBox="0 0 100 32"
      preserveAspectRatio="none"
      aria-hidden
      sx={{ display: 'block', width: '100%', height: 32, color: 'primary.main' }}
    >
      {segments.filter((segment) => segment.length).map((segment) => (
        <polyline
          key={segment[0]}
          points={(segment.length === 1 ? [segment[0], segment[0]] : segment).join(' ')}
          fill="none"
          stroke="currentColor"
          strokeWidth={segment.length === 1 ? 3 : 1.5}
          strokeLinecap="round"
          vectorEffect="non-scaling-stroke"
        />
      ))}
    </Box>
  );
}

function RankHistory({ detail, lensKey }) {
  const { label } = lensOf(lensKey);
  const result = useQuery({
    queryKey: ['economicThemeHistory', detail.economic_theme_id, detail.published_at, HISTORY_DAYS],
    queryFn: () => fetchFullHistory(detail.economic_theme_id, detail.published_at),
    staleTime: 5 * 60_000,
    retry: false,
  });
  let caption;
  let points = null;
  if (result.isError) {
    caption = result.error?.response?.status === 404 ? 'No rank history captured yet.' : 'Rank history unavailable.';
  } else if (!result.data) {
    caption = 'Loading rank history…';
  } else {
    const history = rankHistory(result.data, lensKey);
    const count = history.publications;
    const truncated = Boolean(result.data.truncated);
    if (count === 0) {
      caption = 'No rank history captured yet.';
    } else if (history.points.every((point) => point == null)) {
      caption = truncated
        ? `Not ranked by ${label} in the first ${plural(count, 'publication')} (partial history).`
        : `Not ranked by ${label} in any captured publication of the last ${HISTORY_DAYS} days.`;
    } else {
      points = history.points;
      caption = [
        `${label} percentile`,
        `${truncated ? 'first' : 'last'} ${plural(count, 'publication')}${history.since ? ` since ${formatShortDate(history.since)}` : ''}`,
        history.trend ?? 'too few ranked publications to compare',
        history.hasGaps && 'history has gaps',
        truncated && 'partial history',
      ].filter(Boolean).join(' · ');
    }
  }
  return (
    <Box sx={{ pt: 1, borderTop: 1, borderColor: 'divider' }}>
      <Typography variant="caption" color="text.secondary">{caption}</Typography>
      {points && <Sparkline points={points} />}
    </Box>
  );
}

export default function SignalScorecard({ detail }) {
  const headingId = useId();
  const { theme } = detail;
  const rankings = rankingsOf(theme, detail.ranking_cohorts);
  const { ranked, unranked } = signalScorecard(rankings);
  const lead = leadLens({ rankings });
  const activity = theme.channel_activity ?? {};
  return (
    <Paper variant="outlined" component="section" aria-labelledby={headingId} sx={{ p: 2, height: '100%' }}>
      <Stack spacing={1.5}>
        <Typography id={headingId} variant="overline" component="h2" color="text.secondary" lineHeight={1.5}>
          Signal scorecard
        </Typography>
        {ranked.map(({ metric, ranking }) => {
          const days = activity[metric.key];
          return (
            <Box key={metric.key} data-testid={`score-${metric.key}`}>
              <SignalMeter label={metric.label} ranking={ranking} />
              <Typography variant="caption" color="text.secondary">
                {formatRank(ranking)}
                {Number.isInteger(days) && ` · active on ${plural(days, 'day')}`}
              </Typography>
            </Box>
          );
        })}
        {unranked.map(({ reason, labels, text }) => (
          <Typography key={reason} variant="body2" color="text.secondary" data-testid={`unranked-${reason}`}>
            <Box component="span" fontWeight={600} color="text.primary">{labels.join(' · ')}</Box>
            {`: not ranked, ${text}`}
          </Typography>
        ))}
        {lead && <RankHistory detail={detail} lensKey={lead.key} />}
      </Stack>
    </Paper>
  );
}
