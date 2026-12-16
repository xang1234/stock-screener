import { useMemo, useState } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Alert,
  Box,
  Button,
  Link,
  Pagination,
  Paper,
  Stack,
  Tab,
  Tabs,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import {
  FILTERS_CLEARED,
  LENSES,
  METRICS,
  PREVIEW_ROWS,
  TRENDING_RULE,
  buildCatalogView,
  emptyLensReasons,
  formatPublishedAt,
  lensOf,
  nextCatalogQuery,
  parseCatalogQuery,
  plural,
  rankMove,
  serializeCatalogQuery,
} from './economicCatalogModel';
import { useMarket } from '../../../contexts/MarketContext';
import FollowingInbox from '../following/FollowingInbox';
import RotationView from '../rotation/RotationView';
import EarlyMentions from './EarlyMentions';
import EconomicThemesFilters from './EconomicThemesFilters';
import EconomicThemesTable from './EconomicThemesTable';
import ThemeRow from './ThemeRow';
import ThemeStatusStrip from './ThemeStatusStrip';

function reasonList(cohort) {
  return emptyLensReasons(cohort).map(({ reason, count, text }) => ({ reason, label: `${plural(count, 'theme')}: ${text}` }));
}

function HowRankingsWork({ catalog, counts, onManage }) {
  return (
    <Box component="details" sx={{ mt: 1 }}>
      <Box component="summary" sx={{ cursor: 'pointer', color: 'primary.main', typography: 'body2' }}>
        How rankings work
      </Box>
      <Paper variant="outlined" sx={{ p: 2, mt: 1 }}>
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: 'repeat(2, minmax(0, 1fr))' }, gap: 2 }}>
          {METRICS.map((lens) => {
            const reasons = reasonList(catalog.ranking_cohorts?.[lens.key]).map(({ label }) => label);
            return (
              <Box key={lens.key}>
                <Typography variant="subtitle2">{lens.label}</Typography>
                <Typography variant="body2" color="text.secondary">{lens.description}</Typography>
                <Typography variant="caption" component="div">
                  {`Now: ${counts[lens.key]} of ${counts.all} ranked${reasons.length ? ` · not ranked: ${reasons.join('; ')}` : ''}`}
                </Typography>
              </Box>
            );
          })}
          <Box>
            <Typography variant="subtitle2">Trending (this page’s default)</Typography>
            <Typography variant="body2" color="text.secondary">Every theme ranked in at least one lens. {TRENDING_RULE}</Typography>
          </Box>
        </Box>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2} justifyContent="space-between" alignItems={{ sm: 'center' }} sx={{ mt: 2 }}>
          <Typography variant="caption" color="text.secondary">
            Percentiles compare a theme only with the other themes ranked in the same lens. Ties share a rank.
            Price checks use each theme’s current members, not past membership.
          </Typography>
          <Button variant="outlined" onClick={onManage} sx={{ flexShrink: 0 }}>Manage taxonomy</Button>
        </Stack>
      </Paper>
    </Box>
  );
}

function EmptyLens({ lens, cohort, trendingCount, onLens }) {
  const reasons = reasonList(cohort);
  return (
    <Paper variant="outlined" sx={{ p: 2 }}>
      <Typography fontWeight={700}>No theme is ranked by {lens.label} yet</Typography>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>{lens.description}</Typography>
      {cohort?.status === 'unknown' && (
        <Typography variant="body2">The ranked group could not be verified for this publication.</Typography>
      )}
      {reasons.length > 0 && (
        <Box component="ul" sx={{ m: 0, pl: 3 }}>
          {reasons.map(({ reason, label }) => <Typography component="li" variant="body2" key={reason}>{label}</Typography>)}
        </Box>
      )}
      {trendingCount > 0 && (
        <Button variant="contained" sx={{ mt: 1.5 }} onClick={() => onLens('trending')}>
          See {plural(trendingCount, 'trending theme')}
        </Button>
      )}
    </Paper>
  );
}

function lensCaption(lens, counts) {
  if (lens === 'trending') return `${plural(counts.trending, 'theme')} ranked in at least one lens`;
  if (lens === 'all') return `${plural(counts.all, 'theme')}, ranked first`;
  const n = counts[lens];
  return n ? `${n} ranked by ${lensOf(lens).label} · percentile within ${n} · ties share a rank` : null;
}

export default function EconomicThemesOverview({
  catalog,
  refreshFailed,
  onRetry,
  selectedThemeId,
  onOpenTheme,
  onManage,
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const [expandedLens, setExpandedLens] = useState(null);
  const { selectedMarket } = useMarket();
  const follow = { market: selectedMarket, generationId: catalog.generation_id, publishedAt: catalog.published_at };
  const view = useMemo(
    () => buildCatalogView(catalog, parseCatalogQuery(searchParams)),
    [catalog, searchParams],
  );
  const { query, counts } = view;
  const rotation = searchParams.get('view') === 'rotation';
  const setQuery = (nextQuery, nextRotation = rotation) => {
    const params = serializeCatalogQuery(nextQuery);
    if (nextRotation) params.set('view', 'rotation');
    setSearchParams(params, { replace: true });
  };
  const update = (patch) => setQuery(nextCatalogQuery(query, patch));
  const sortBy = (key) => update(
    query.sort === key ? { dir: query.dir === 'asc' ? 'desc' : 'asc' } : { sort: key },
  );
  const publishedAt = formatPublishedAt(catalog.published_at);
  const themeCount = catalog.themes?.length ?? 0;
  const priced = view.rows.find((row) => row.price)?.price;
  let scope = priced ? `price checks are ${priced.market}` : null;
  if (query.market) scope = `stock counts${priced ? ' and price checks' : ''} are ${query.market}`;
  const meta = [
    publishedAt ? `Updated ${publishedAt}` : 'Publication time unavailable',
    `${plural(themeCount, 'theme')} tracked`,
    `ranks are global across markets${scope ? `; ${scope}` : ''}`,
  ].join(' · ');
  const showMoves = query.lens === 'trending'
    ? view.movers.up.length + view.movers.down.length > 0
    : query.lens !== 'all' && view.list.some((row) => rankMove(row, query.lens));
  const noMatch = (
    <Alert
      severity="info"
      action={<Button color="inherit" onClick={() => update(FILTERS_CLEARED)}>Reset filters</Button>}
    >
      No themes match these filters.
    </Alert>
  );

  let body;
  if (themeCount === 0) {
    body = <Alert severity="info">This publication has no economic themes.</Alert>;
  } else if (rotation) {
    body = (
      <RotationView
        catalog={catalog}
        query={query}
        market={catalog.market ?? selectedMarket}
        selectedThemeId={selectedThemeId}
        onOpenTheme={onOpenTheme}
        onResetFilters={() => update(FILTERS_CLEARED)}
      />
    );
  } else if (query.lens === 'all') {
    body = view.total === 0 ? noMatch : (
      <>
        <EconomicThemesTable
          rows={view.list}
          query={query}
          onSort={sortBy}
          onOpen={onOpenTheme}
          selectedId={selectedThemeId}
          benchmark={view.hasPrices ? priced.benchmark : null}
        />
        {view.pageCount > 1 && (
          <Pagination sx={{ mt: 2 }} count={view.pageCount} page={view.page} onChange={(_, page) => update({ page })} />
        )}
      </>
    );
  } else if (counts[query.lens] === 0 && query.lens !== 'trending') {
    body = (
      <EmptyLens
        lens={lensOf(query.lens)}
        cohort={catalog.ranking_cohorts?.[query.lens]}
        trendingCount={counts.trending}
        onLens={(lens) => update({ lens })}
      />
    );
  } else {
    const selectedIndex = view.list.findIndex((row) => row.id === selectedThemeId);
    const expanded = expandedLens === query.lens || Boolean(query.q.trim()) || selectedIndex >= PREVIEW_ROWS;
    const shown = expanded ? view.list : view.list.slice(0, PREVIEW_ROWS);
    let ranked;
    if (counts.trending === 0) {
      ranked = (
        <Paper variant="outlined" sx={{ p: 2 }}>
          <Typography fontWeight={700}>No theme is ranked in any lens yet</Typography>
          <Typography variant="body2" color="text.secondary">
            Every theme below is an early mention: seen in evidence, but too thin to rank.
          </Typography>
        </Paper>
      );
    } else if (view.list.length === 0) {
      ranked = view.filtered ? (
        <Alert
          severity="info"
          action={<Button color="inherit" onClick={() => update(FILTERS_CLEARED)}>Reset filters</Button>}
        >
          {query.lens === 'trending' && view.early.length > 0
            ? 'No ranked themes match these filters.'
            : 'No themes match these filters.'}
        </Alert>
      ) : null;
    } else {
      ranked = (
        <Paper variant="outlined">
          <Box role="list" aria-label={`Themes ranked by ${lensOf(query.lens).label}`}>
            {shown.map((row) => (
              <ThemeRow
                key={row.id}
                row={row}
                lens={query.lens}
                selected={row.id === selectedThemeId}
                onOpen={onOpenTheme}
                showPrice={view.hasPrices}
                showMoves={showMoves}
                follow={follow}
              />
            ))}
          </Box>
          {shown.length < view.list.length && (
            <Button fullWidth onClick={() => setExpandedLens(query.lens)} sx={{ py: 1.25 }}>
              Show {view.list.length - shown.length} more ranked themes
            </Button>
          )}
        </Paper>
      );
    }
    body = (
      <Stack spacing={2}>
        {ranked}
        {query.lens === 'trending' ? (
          <EarlyMentions
            rows={view.early}
            total={view.early.length}
            noStocks={view.early.filter((row) => row.stockCount === 0).length}
            open={
              counts.trending === 0
              || (view.filtered && view.early.length > 0)
              || view.early.some((row) => row.id === selectedThemeId)
            }
            onOpen={onOpenTheme}
          />
        ) : (
          <Typography variant="body2" color="text.secondary">
            {`${plural(counts.all - counts[query.lens], 'theme')} not ranked by ${lensOf(query.lens).label}. `}
            <Link component="button" type="button" onClick={() => update({ lens: 'all' })}>See all mentions</Link>
          </Typography>
        )}
      </Stack>
    );
  }
  const caption = lensCaption(query.lens, counts);

  return (
    <>
      <Box sx={{ mb: 2 }}>
        <Stack direction="row" spacing={2} justifyContent="space-between" alignItems="flex-start" flexWrap="wrap" useFlexGap>
          <Typography variant="h4" component="h1">Economic Themes</Typography>
          <FollowingInbox catalog={catalog} />
        </Stack>
        <Typography color="text.secondary">
          What markets are talking about, what the evidence supports, and whether prices agree.
        </Typography>
        <Typography variant="body2" color="text.secondary">{meta}</Typography>
        <HowRankingsWork catalog={catalog} counts={counts} onManage={onManage} />
      </Box>

      {refreshFailed && (
        <Alert
          severity="warning"
          sx={{ mb: 2 }}
          action={<Button color="inherit" onClick={onRetry}>Retry</Button>}
        >
          Could not check for a newer publication. Showing the last one loaded.
        </Alert>
      )}

      {themeCount > 0 && (
        <>
          <ThemeStatusStrip catalog={catalog} view={view} onOpen={onOpenTheme} />
          <ToggleButtonGroup
            exclusive
            size="small"
            value={rotation ? 'rotation' : 'rankings'}
            onChange={(_, value) => value && setQuery(query, value === 'rotation')}
            aria-label="Overview view"
            sx={{ mb: 1 }}
          >
            <ToggleButton value="rankings">Rankings</ToggleButton>
            <ToggleButton value="rotation">Rotation</ToggleButton>
          </ToggleButtonGroup>
          {!rotation && (
            <Tabs
              value={query.lens}
              onChange={(_, lens) => update({ lens })}
              variant="scrollable"
              allowScrollButtonsMobile
              aria-label="Ranking lens"
              sx={{ borderBottom: 1, borderColor: 'divider' }}
            >
              {LENSES.map((lens) => {
                const count = counts[lens.key];
                return (
                  <Tab
                    key={lens.key}
                    value={lens.key}
                    title={lens.description}
                    sx={count ? undefined : { color: 'text.disabled' }}
                    label={(
                      <span>
                        {lens.label}
                        {' '}
                        <Box
                          component="span"
                          sx={{
                            px: 0.75,
                            borderRadius: 1,
                            border: '1px solid',
                            borderStyle: count ? 'solid' : 'dashed',
                            borderColor: 'divider',
                          }}
                        >
                          {count}
                        </Box>
                      </span>
                    )}
                  />
                );
              })}
            </Tabs>
          )}
          <EconomicThemesFilters
            query={query}
            options={view.options}
            filtered={view.filtered}
            searchTickers={view.rows.some((row) => row.tickers.length > 0)}
            onChange={update}
          />
          {caption && !rotation && <Typography variant="caption" color="text.secondary" component="p" sx={{ mb: 1 }}>{caption}</Typography>}
        </>
      )}

      {body}
    </>
  );
}
