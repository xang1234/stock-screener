import { Alert, Box, Link, Paper, Stack, Typography } from '@mui/material';
import {
  CHANNELS,
  formatRank,
  formatShortDate,
  leadLens,
  lensOf,
  plural,
  rankMove,
} from './economicCatalogModel';

const joinLabels = (labels) => (labels.length > 1
  ? `${labels.slice(0, -1).join(', ')} and ${labels.at(-1)}`
  : labels[0]);

function Tile({ eyebrow, value, sub, color }) {
  return (
    <Paper variant="outlined" sx={{ p: 1.5, minWidth: 0 }}>
      <Typography variant="caption" color="text.secondary" component="div">{eyebrow}</Typography>
      <Typography variant="h5" component="div" fontWeight={700} noWrap title={String(value)} color={color}>
        {value}
      </Typography>
      <Typography variant="caption" color="text.secondary" component="div">{sub}</Typography>
    </Paper>
  );
}

function stallNotice(catalog) {
  const history = catalog.history_window;
  if (!history?.unchanged_since || history.has_gap) return null;
  if (!(Date.parse(history.unchanged_since) < Date.parse(catalog.published_at))) return null;
  const count = history.publications_count;
  return `No rank changes since ${formatShortDate(history.unchanged_since)}`
    + `${Number.isInteger(count) ? ` (${plural(count, 'publication')})` : ''}. New evidence may not be arriving.`;
}

function priceTile(trending, rows) {
  const benchmark = rows.find((row) => row.price)?.price.benchmark ?? 'benchmark';
  const priced21 = trending.filter((row) => row.price?.rel21 != null);
  const priced5 = trending.filter((row) => row.price?.rel5 != null);
  const beat21 = priced21.filter((row) => row.price.rel21 > 0).length;
  const beat5 = priced5.filter((row) => row.price.rel5 > 0).length;
  const single = trending.filter((row) => row.price?.singleStock).length;
  const sub = [
    priced5.length > 0 ? `${beat5} of ${priced5.length} over 5d` : 'no 5d prices yet',
    single > 0 && `${single} single-stock`,
  ].filter(Boolean).join(' · ');
  return {
    eyebrow: `Beating ${benchmark} · 21d`,
    value: priced21.length > 0 ? `${beat21} of ${priced21.length}` : '—',
    sub,
    color: priced21.length > 0 && beat21 === 0 ? 'error.main' : undefined,
  };
}

function movesTile(trending, history, stalled) {
  const tile = (value, sub) => ({ eyebrow: 'Rank moves · 7d', value, sub });
  const deltas = trending.map((row) => rankMove(row, leadLens(row).key)).filter((delta) => delta != null);
  const up = deltas.filter((delta) => delta > 0).length;
  const down = deltas.filter((delta) => delta < 0).length;
  if (up || down) return tile(`${up}▲ ${down}▼`, 'themes changing place in their lead lens');
  if (history?.has_gap) return tile('Unknown', 'rank history has a gap');
  if (!deltas.length) return tile('Unknown', 'no earlier ranks to compare');
  if (deltas.length < trending.length) {
    return tile('Unknown', `${deltas.length} of ${trending.length} compared; none of those moved`);
  }
  return tile('None', stalled ? `unchanged since ${formatShortDate(history.unchanged_since)}` : 'no theme changed place');
}

export default function ThemeStatusStrip({ catalog, view, onOpen }) {
  const { rows, trending, counts, movers } = view;
  const live = CHANNELS.filter(({ key }) => counts[key] > 0);
  const missing = CHANNELS.filter(({ key }) => counts[key] === 0).map(({ label }) => label);
  const stall = stallNotice(catalog);
  const top = trending[0];
  const topLead = top && leadLens(top);
  const hasMoves = rows.some((row) => row.rankChange) || catalog.history_window?.has_gap === true;

  const tiles = [
    {
      eyebrow: 'Ranked themes',
      value: `${counts.trending} of ${counts.all}`,
      sub: `${plural(counts.all - counts.trending, 'early mention')} not ranked yet`,
    },
    {
      eyebrow: 'Signal types live',
      value: `${live.length} of ${CHANNELS.length}`,
      sub: live.map(({ label }) => label).join(', ') || 'None',
    },
    view.hasPrices ? priceTile(trending, rows) : {
      eyebrow: 'Confirmed',
      value: counts.broad_confirmation,
      sub: counts.broad_confirmation ? 'themes with 2+ signal types agreeing' : 'none with 2+ signal types yet',
    },
    hasMoves ? movesTile(trending, catalog.history_window, Boolean(stall)) : {
      eyebrow: 'Top theme',
      value: top ? top.name ?? 'Unnamed theme' : 'None',
      sub: top
        ? `${lensOf(topLead.key).label} ${formatRank(topLead.ranking)} · ${top.stockLabel}`
        : 'no theme is ranked yet',
    },
  ];
  const moved = [...movers.up, ...movers.down];

  return (
    <Stack spacing={1.5} sx={{ mb: 2 }}>
      {(missing.length > 0 || stall) && (
        <Alert severity="info" variant="outlined">
          {missing.length > 0 && (
            <>
              <Typography fontWeight={700}>
                {live.length
                  ? `Early read: only ${joinLabels(live.map(({ label }) => label))} ${live.length === 1 ? 'is' : 'are'} ranking themes so far`
                  : 'Early read: no signal type is ranking themes yet'}
              </Typography>
              <Typography variant="body2">
                {`${counts.trending} of ${counts.all} themes have enough evidence to rank. `}
                {`${joinLabels(missing)} ${missing.length === 1 ? 'has' : 'have'} no ranked themes yet`}
                {live.length < 2 && counts.broad_confirmation === 0 ? ', so nothing can be Confirmed. ' : '. '}
                These lenses fill in as earnings, filings and price signals attach to themes.
              </Typography>
            </>
          )}
          {stall && <Typography variant="body2" sx={{ mt: missing.length ? 0.5 : 0 }}>{stall}</Typography>}
        </Alert>
      )}
      <Box sx={{ display: 'grid', gridTemplateColumns: { xs: 'repeat(2, minmax(0, 1fr))', md: 'repeat(4, minmax(0, 1fr))' }, gap: 1.5 }}>
        {tiles.map((tile) => <Tile key={tile.eyebrow} {...tile} />)}
      </Box>
      {moved.length > 0 && (
        <Paper variant="outlined" sx={{ px: 1.5, py: 1 }}>
          <Stack direction="row" spacing={2} useFlexGap flexWrap="wrap" alignItems="center">
            <Typography variant="caption" color="text.secondary">Biggest moves · 7d</Typography>
            {moved.map(({ row, delta }) => (
              <Stack key={row.id} direction="row" spacing={0.5} alignItems="baseline">
                <Link component="button" type="button" variant="body2" fontWeight={600} onClick={() => onOpen(row)}>
                  {row.name ?? 'Unnamed theme'}
                </Link>
                <Typography variant="caption" color={delta > 0 ? 'success.main' : 'error.main'}>
                  {`${delta > 0 ? '▲' : '▼'}${Math.abs(delta)}`}
                </Typography>
              </Stack>
            ))}
          </Stack>
        </Paper>
      )}
    </Stack>
  );
}
