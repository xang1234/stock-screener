import { useId, useMemo, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Alert,
  Box,
  Button,
  Checkbox,
  Chip,
  CircularProgress,
  FormControlLabel,
  Paper,
  Stack,
  TextField,
  Typography,
} from '@mui/material';
import { getEconomicThemeRotation } from '../../../api/economicThemes';
import { buildCatalogView, formatShortDate, plural } from '../catalog/economicCatalogModel';
import {
  ROTATION_CHANNELS,
  WINDOWS,
  Y_AXES,
  buildRotationView,
  formatPoints,
  rotationReasonText,
} from './rotationModel';
import RotationScatter from './RotationScatter';
import RotationTable from './RotationTable';

const ERRORS = {
  generation_not_found: 'History for this publication is not recorded yet, so it cannot be compared. Try again shortly.',
  economic_theme_history_not_found: 'No publication history is recorded yet.',
};
const LEGEND = 'Shape and colour show the 7-day news flow rank move: ▲ up, ▼ down, ● unchanged, ○ unknown. '
  + 'Size is the number of stocks. Dashed lines mark low (below 50) and high (75 and above).';

const cohortSize = (cohorts, key) => (cohorts?.[key]?.status === 'known' ? cohorts[key].size : 'unverified');

function Summary({ rotation, counts }) {
  const comparisons = WINDOWS.map(({ key }) => {
    const window = rotation.windows?.[key] ?? {};
    return window.reason
      ? `${key} changes unavailable: ${rotationReasonText(window.reason)}`
      : `${key} compares with the ${formatShortDate(window.baseline_published_at)} publication`;
  });
  const sizes = (cohorts) => ROTATION_CHANNELS.map(({ key }) => cohortSize(cohorts, key)).join(' · ');
  const earlier = WINDOWS
    .map(({ key }) => rotation.windows?.[key])
    .filter((window) => window?.ranking_cohorts)
    .map((window) => ` Ranked ${formatShortDate(window.baseline_published_at)}: ${sizes(window.ranking_cohorts)}.`);
  const now = ROTATION_CHANNELS.map(({ key, label }) => `${label} ${cohortSize(rotation.ranking_cohorts, key)}`).join(' · ');
  const moves = ROTATION_CHANNELS
    .map(({ key, label }) => `${label} ${counts.moves[key].rising} rising, ${counts.moves[key].falling} falling`)
    .join('; ');
  return (
    <Box>
      <Typography variant="body2">
        {`${plural(counts.shown, 'theme')} · ${counts.split} with a split between signals · 7d moves: ${moves}`}
      </Typography>
      <Typography variant="caption" color="text.secondary" component="p">{comparisons.join(' · ')}</Typography>
      <Typography variant="caption" color="text.secondary" component="p">{`Ranked now: ${now}.${earlier.join('')}`}</Typography>
    </Box>
  );
}

function trailText(trail) {
  if (trail.length === 0) return 'No recorded history in the last 28 days.';
  const breaks = trail
    .filter((point) => point.break_before)
    .map((point) => `${formatShortDate(point.published_at)} (${rotationReasonText(point.break_before)})`);
  return `History: ${plural(trail.length, 'publication')}, ${formatShortDate(trail[0].published_at)} to `
    + `${formatShortDate(trail.at(-1).published_at)}.${breaks.length ? ` Breaks before ${breaks.join(', ')}.` : ''}`;
}

function SelectedTheme({ row, onOpen }) {
  return (
    <Paper component="section" aria-label="Selected theme" variant="outlined" sx={{ p: 2 }}>
      {row ? (
        <Stack spacing={1}>
          <Typography variant="subtitle1" fontWeight={700}>{row.name}</Typography>
          <Typography variant="body2">
            {ROTATION_CHANNELS.map(({ key, label }) => {
              const { percentile, level } = row.channels[key];
              return percentile === null ? `${label} not ranked` : `${label} ${formatPoints(percentile)} ${level}`;
            }).join(' · ')}
          </Typography>
          {row.labels.map((label) => <Typography key={label} variant="body2" color="text.secondary">{label}</Typography>)}
          <Typography variant="caption" color="text.secondary">{trailText(row.trail)}</Typography>
          <Button variant="contained" onClick={() => onOpen(row)} sx={{ alignSelf: 'flex-start' }}>Open theme</Button>
        </Stack>
      ) : (
        <Typography variant="body2" color="text.secondary">
          Select a theme on the chart or in the table to see its trail and open it.
        </Typography>
      )}
    </Paper>
  );
}

/**
 * Rotation for the overview's publication and filters: fundamentals against
 * technicals (or market strength), with a synchronized table.
 */
export default function RotationView({ catalog, query, market, selectedThemeId, onOpenTheme, onResetFilters }) {
  const axisId = useId();
  const [axisKey, setAxisKey] = useState('technical');
  const [labelFilter, setLabelFilter] = useState(null);
  const [selectedId, setSelectedId] = useState(selectedThemeId ?? null);
  const [allTrails, setAllTrails] = useState(false);
  const generationId = catalog.generation_id;
  const rotationQuery = useQuery({
    queryKey: ['economicThemeRotation', generationId, market],
    queryFn: () => getEconomicThemeRotation({ market, generationId }),
    retry: false,
    staleTime: 60_000,
  });
  const catalogRows = useMemo(() => {
    const matching = buildCatalogView(catalog, { ...query, lens: 'trending' });
    return [...matching.list, ...matching.early];
  }, [catalog, query]);
  const view = useMemo(
    () => (rotationQuery.data ? buildRotationView(rotationQuery.data, catalogRows, axisKey) : null),
    [rotationQuery.data, catalogRows, axisKey],
  );

  if (rotationQuery.isPending) {
    return (
      <Box sx={{ display: 'flex', justifyContent: 'center', py: 6 }}>
        <CircularProgress aria-label="Loading rotation" />
      </Box>
    );
  }
  if (rotationQuery.isError) {
    const code = rotationQuery.error?.response?.data?.detail?.code;
    return (
      <Alert
        severity={ERRORS[code] ? 'info' : 'error'}
        action={<Button color="inherit" onClick={() => rotationQuery.refetch()}>Retry</Button>}
      >
        {ERRORS[code] ?? 'Could not load rotation.'}
      </Alert>
    );
  }
  const rotation = rotationQuery.data;
  if (!rotation.themes?.length) return <Alert severity="info">No themes to compare in this publication.</Alert>;
  if (view.rows.length === 0) {
    return (
      <Alert severity="info" action={<Button color="inherit" onClick={onResetFilters}>Reset filters</Button>}>
        No themes match these filters.
      </Alert>
    );
  }

  const label = view.counts.labels.some((entry) => entry.label === labelFilter) ? labelFilter : null;
  const keep = (row) => !label || row.labels.includes(label);
  const unplotted = view.unplotted.filter(keep).length;
  return (
    <Stack spacing={2}>
      <Summary rotation={rotation} counts={view.counts} />
      {rotation.reason && (
        <Alert severity="warning">{`Showing the last recorded publication: ${rotationReasonText(rotation.reason)}.`}</Alert>
      )}
      {view.counts.labels.length > 0 && (
        <Stack direction="row" spacing={1} flexWrap="wrap" useFlexGap>
          {view.counts.labels.map(({ label: text, count }) => (
            <Chip
              key={text}
              label={`${text} · ${count}`}
              aria-label={`${text}: ${plural(count, 'theme')}`}
              aria-pressed={label === text}
              color={label === text ? 'primary' : 'default'}
              variant={label === text ? 'filled' : 'outlined'}
              onClick={() => setLabelFilter(label === text ? null : text)}
            />
          ))}
        </Stack>
      )}
      <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 2fr) minmax(0, 1fr)' }, gap: 2, alignItems: 'start' }}>
        <Paper variant="outlined" sx={{ p: 2, minWidth: 0 }}>
          <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} alignItems={{ sm: 'center' }} sx={{ mb: 1 }}>
            <TextField
              id={axisId}
              select
              size="small"
              label="Vertical axis"
              value={view.axis.key}
              onChange={(event) => setAxisKey(event.target.value)}
              SelectProps={{ native: true }}
            >
              {Y_AXES.map((axis) => <option key={axis.key} value={axis.key}>{axis.label}</option>)}
            </TextField>
            {!view.axis.market && (
              <FormControlLabel
                control={<Checkbox checked={allTrails} onChange={(event) => setAllTrails(event.target.checked)} />}
                label="Show every trail"
              />
            )}
          </Stack>
          <RotationScatter
            rows={view.plotted.filter(keep)}
            axis={view.axis}
            selectedId={selectedId}
            onSelect={setSelectedId}
            allTrails={allTrails}
          />
          <Typography variant="caption" color="text.secondary" component="p">{LEGEND}</Typography>
          {view.axis.market && (
            <Typography variant="caption" component="p">
              Market strength is the cached basket return, not evidence activity. Trails show evidence history, so they are hidden here.
            </Typography>
          )}
          {unplotted > 0 && (
            <Typography variant="caption" color="text.secondary" component="p">
              {`${plural(unplotted, 'theme')} not plotted: no value on this axis or no fundamentals percentile. The table lists every theme.`}
            </Typography>
          )}
        </Paper>
        <SelectedTheme row={view.rows.find((row) => row.id === selectedId)} onOpen={onOpenTheme} />
      </Box>
      <RotationTable
        rows={view.rows.filter(keep)}
        selectedId={selectedId}
        onSelect={setSelectedId}
        onOpen={onOpenTheme}
        windows={rotation.windows}
        market={rotation.market}
        lastSession={rotation.market_strength?.last_completed_session}
      />
    </Stack>
  );
}
