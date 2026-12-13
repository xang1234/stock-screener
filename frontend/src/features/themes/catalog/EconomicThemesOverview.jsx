import { useMemo } from 'react';
import { useSearchParams } from 'react-router-dom';
import {
  Alert,
  Box,
  Button,
  Pagination,
  Stack,
  Typography,
} from '@mui/material';
import {
  FILTERS_CLEARED,
  buildCatalogView,
  formatPublishedAt,
  nextCatalogQuery,
  parseCatalogQuery,
  serializeCatalogQuery,
} from './economicCatalogModel';
import EconomicThemesCards from './EconomicThemesCards';
import EconomicThemesFilters from './EconomicThemesFilters';
import EconomicThemesTable from './EconomicThemesTable';

/** The ranked overview; its filters, sort, page and layout live in the URL. */
export default function EconomicThemesOverview({
  catalog,
  refreshFailed,
  onRetry,
  selectedThemeId,
  onOpenTheme,
  onManage,
}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const view = useMemo(
    () => buildCatalogView(catalog, parseCatalogQuery(searchParams)),
    [catalog, searchParams],
  );
  const { query } = view;
  const update = (patch) => setSearchParams(
    serializeCatalogQuery(nextCatalogQuery(query, patch)),
    { replace: true },
  );
  const sortBy = (key) => update(
    query.sort === key ? { dir: query.dir === 'asc' ? 'desc' : 'asc' } : { sort: key },
  );
  const publishedAt = formatPublishedAt(catalog.published_at);
  const themeCount = catalog.themes?.length ?? 0;
  const results = { rows: view.rows, onOpen: onOpenTheme, selectedId: selectedThemeId };

  let body;
  if (themeCount === 0) {
    body = <Alert severity="info">This publication has no economic themes.</Alert>;
  } else if (view.total === 0) {
    body = (
      <Alert
        severity="info"
        action={<Button color="inherit" onClick={() => update(FILTERS_CLEARED)}>Reset filters</Button>}
      >
        No themes match these filters.
      </Alert>
    );
  } else if (query.view === 'cards') {
    body = <EconomicThemesCards {...results} />;
  } else {
    body = <EconomicThemesTable {...results} query={query} onSort={sortBy} />;
  }

  return (
    <>
      <Stack
        direction={{ xs: 'column', sm: 'row' }}
        justifyContent="space-between"
        alignItems={{ xs: 'flex-start', sm: 'center' }}
        spacing={2}
        sx={{ mb: 2 }}
      >
        <Box>
          <Typography variant="h4">Economic Themes</Typography>
          <Typography color="text.secondary">
            {publishedAt ? `Published ${publishedAt}` : 'Publication time unavailable'}
            {` · ${themeCount} ${themeCount === 1 ? 'theme' : 'themes'} · ranks are global across markets`}
          </Typography>
        </Box>
        <Button variant="outlined" onClick={onManage}>Manage</Button>
      </Stack>

      {refreshFailed && (
        <Alert
          severity="warning"
          sx={{ mb: 2 }}
          action={<Button color="inherit" onClick={onRetry}>Retry</Button>}
        >
          Could not check for a newer publication. Showing the last one loaded.
        </Alert>
      )}

      <EconomicThemesFilters
        query={query}
        options={view.options}
        filtered={view.filtered}
        onChange={update}
      />
      {query.market && (
        <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>
          Showing themes with {query.market} constituents. Stock counts are {query.market} only; ranks stay global.
        </Typography>
      )}

      {body}

      {view.pageCount > 1 && (
        <Pagination
          sx={{ mt: 2 }}
          count={view.pageCount}
          page={view.page}
          onChange={(_, page) => update({ page })}
        />
      )}
    </>
  );
}
