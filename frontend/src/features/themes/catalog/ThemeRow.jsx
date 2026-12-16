import { Box, Chip, Link, Stack, Typography } from '@mui/material';
import { alpha } from '@mui/material/styles';
import FollowButton from '../following/FollowButton';
import { formatSpread, reasonText, signColor } from '../research/marketContextModel';
import { leadLens, lensOf, plural, rankMove } from './economicCatalogModel';
import SignalMeter, { ChannelDots } from './SignalMeter';

export function ThemeBadges({ lifecycle, emerging, isNew }) {
  const badges = [
    lifecycle === 'established' && 'Established',
    lifecycle === 'reactivated' && 'Reactivated',
    emerging && 'Emerging',
    isNew && 'New',
  ].filter(Boolean);
  return badges.map((label) => (
    <Chip
      key={label}
      size="small"
      label={label}
      variant={label === 'Established' || label === 'Reactivated' ? 'outlined' : 'filled'}
      color={label === 'Emerging' || label === 'New' ? 'primary' : 'default'}
    />
  ));
}

export function PriceCell({ price, stockCount }) {
  if (price?.rel21 != null) {
    return (
      <>
        <Typography fontWeight={700} color={signColor(price.rel21)}>{formatSpread(price.rel21)}</Typography>
        <Typography variant="caption" color="text.secondary">21d vs {price.benchmark}</Typography>
      </>
    );
  }
  let why = 'no price check';
  if (price) why = reasonText(price.reason);
  else if (stockCount === 0) why = 'no listed stocks';
  return (
    <>
      <Typography color="text.secondary">—</Typography>
      <Typography variant="caption" color="text.secondary">{why}</Typography>
    </>
  );
}

export function RankMove({ delta }) {
  if (delta == null) return null;
  if (delta === 0) return <Typography variant="caption" color="text.secondary">no change</Typography>;
  return (
    <Typography variant="caption" color={signColor(delta)}>
      {`${delta > 0 ? '▲' : '▼'} ${plural(Math.abs(delta), 'place')}`}
    </Typography>
  );
}

function TickerChips({ tickers }) {
  if (!tickers.length) return null;
  return (
    <>
      {tickers.slice(0, 4).map((symbol) => (
        <Chip key={symbol} size="small" variant="outlined" label={symbol} sx={{ fontFamily: 'monospace' }} />
      ))}
      {tickers.length > 4 && <Typography variant="caption" color="text.secondary">+{tickers.length - 4}</Typography>}
    </>
  );
}

export default function ThemeRow({ row, lens, selected, onOpen, showPrice, showMoves, follow }) {
  const lead = lens === 'trending' ? leadLens(row) : { key: lens, ranking: row.rankings[lens] };
  const { ranking } = lead;
  const lensMeta = lensOf(lead.key);
  const side = showPrice || showMoves;
  return (
    <Box
      role="listitem"
      onClick={() => onOpen(row)}
      sx={{
        display: 'grid',
        gridTemplateColumns: {
          xs: '52px minmax(0, 1fr)',
          md: `64px minmax(0, 1fr) 200px${side ? ' 120px' : ''}`,
        },
        columnGap: 2,
        rowGap: 1,
        alignItems: 'center',
        px: 2,
        py: 1.5,
        cursor: 'pointer',
        borderBottom: 1,
        borderColor: 'divider',
        bgcolor: selected ? (theme) => alpha(theme.palette.primary.main, 0.08) : undefined,
        '&:hover': { bgcolor: 'action.hover' },
      }}
    >
      <Box sx={{ textAlign: 'center', alignSelf: 'start' }}>
        <Typography variant="h6" component="div" fontWeight={700} lineHeight={1.2}>{ranking.rank}</Typography>
        <Typography variant="caption" color="text.secondary" display="block">
          {lens === 'trending' ? lensMeta.short : ranking.size ? `of ${ranking.size}` : null}
        </Typography>
        {ranking.tiedCount > 1 && (
          <Typography variant="caption" color="warning.main" display="block">tie ×{ranking.tiedCount}</Typography>
        )}
      </Box>
      <Box sx={{ minWidth: 0 }}>
        <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
          <Link
            component="button"
            type="button"
            color="inherit"
            underline="hover"
            variant="subtitle1"
            fontWeight={700}
            textAlign="left"
          >
            {row.name ?? 'Unnamed theme'}
          </Link>
          <ThemeBadges lifecycle={row.lifecycle} emerging={row.rankings.emerging.ranked} isNew={row.isNew} />
          {follow && <FollowButton compact themeId={row.id} name={row.name} surface="overview" {...follow} />}
        </Stack>
        <Typography variant="body2" color="text.secondary" noWrap title={row.mechanism ?? undefined}>
          {row.mechanism ?? 'No mechanism published.'}
        </Typography>
        <Stack direction="row" spacing={0.75} alignItems="center" flexWrap="wrap" useFlexGap sx={{ mt: 0.5 }}>
          <TickerChips tickers={row.tickers} />
          <Typography variant="caption" color="text.secondary">{row.stockLabel} · {row.sourceLabel}</Typography>
        </Stack>
      </Box>
      <Stack spacing={0.75} sx={{ gridColumn: { xs: 2, md: 'auto' }, minWidth: 0 }}>
        <SignalMeter label={lensMeta.label} ranking={ranking} />
        <ChannelDots row={row} />
      </Stack>
      {side && (
        <Box sx={{ gridColumn: { xs: 2, md: 'auto' }, textAlign: { md: 'right' } }}>
          {showPrice && <PriceCell price={row.price} stockCount={row.stockCount} />}
          {showMoves && <Box><RankMove delta={rankMove(row, lead.key)} /></Box>}
        </Box>
      )}
    </Box>
  );
}
