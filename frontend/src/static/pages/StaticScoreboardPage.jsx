import { useState } from 'react';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Chip,
  CircularProgress,
  LinearProgress,
  Paper,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  TableSortLabel,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';

import { FactorAttributionPanel } from '../../components/Validation/FactorAttributionCard';
import { SIGNIFICANT_T, formatPct } from '../../components/Validation/factorCopy';
import { formatPercent } from '../../utils/formatUtils';
import { useStaticMarket } from '../StaticMarketContext';
import {
  resolveStaticMarketEntry,
  useStaticFactorAttribution,
  useStaticManifest,
  useStaticScoreboard,
} from '../dataClient';

const HORIZONS = [5, 20, 60];
const ORIGIN_SECTIONS = [
  { origin: 'live', title: 'Recorded live', collapsed: false },
  {
    origin: 'artifact',
    title: 'Recovered',
    badge: 'Not live',
    detail: 'Recovered from retained build artifacts, not recorded live.',
    collapsed: true,
  },
  {
    origin: 'artifact_pre_stage_fix',
    title: 'Recovered, pre-Stage fix',
    badge: 'Not live',
    detail: 'Recovered from retained build artifacts, not recorded live, from before the Stage calculation fix (#671).',
    collapsed: true,
  },
  {
    origin: 'replay',
    title: 'Replayed',
    badge: 'Not live',
    detail: "Reconstructed from stored prices with today's screen code, for days before recording began."
      + ' Stocks that delisted before the replay may be missing.',
    collapsed: true,
  },
];

const MINIMUM_SAMPLE = 20;

const formatRate = (rate) => (rate == null ? '-' : `${Math.round(rate * 100)}%`);

const percentColumn = (label, short, field) => ({
  label,
  short,
  value: (horizon) => formatPercent(horizon[field]),
  sortValue: (horizon) => horizon[field],
  toned: true,
});
const rateColumn = (label, short, field) => ({
  label,
  short,
  value: (horizon) => formatRate(horizon[field]),
  sortValue: (horizon) => horizon[field],
  toned: false,
});

// Phones have room for four stat columns, so wider-only columns repeat their gist under the screen name.
const WIDE_ONLY_SX = { display: { xs: 'none', sm: 'table-cell' } };

// Why a horizon has no alpha. A file written before the column has no capm, so its dash has no reason.
const ALPHA_UNAVAILABLE = {
  no_picks: 'No picks held yet',
  insufficient_overlap: 'Under 30 days of data',
  no_factor_data: 'No benchmark prices to fit against',
  degenerate_fit: 'No stable fit',
};
const alphaOf = (horizon) => (horizon.capm?.status === 'ok' ? horizon.capm.alpha_annualized_pct ?? null : null);

function Unavailable({ reason }) {
  if (!reason) return '—';
  return (
    // Relative, so the hidden reason stays inside the table's scroll area instead of widening the page.
    <Box component="span" title={reason} sx={{ position: 'relative' }}>
      —<Box component="span" sx={VISUALLY_HIDDEN}>{` ${reason}`}</Box>
    </Box>
  );
}

const alphaColumn = {
  label: 'Alpha',
  short: 'α',
  help: "Yearly return beyond what the market's moves explain (CAPM against the benchmark). Bold when significant.",
  value: (horizon) => {
    const alpha = alphaOf(horizon);
    return alpha == null ? <Unavailable reason={ALPHA_UNAVAILABLE[horizon.capm?.status]} /> : formatPct(alpha);
  },
  sortValue: alphaOf,
  toned: true,
  sx: WIDE_ONLY_SX,
  // Alpha carries its own noise test, which stands in for the row's thin flag and the flat band.
  solid: (horizon) => alphaOf(horizon) != null && Math.abs(horizon.capm.alpha_t) >= SIGNIFICANT_T,
  flatBand: 0,
};

const STAT_COLUMNS = [
  percentColumn('Median', 'Median', 'median_return_pct'),
  rateColumn('Positive', 'Pos.', 'positive_rate'),
  rateColumn('Beat benchmark', 'Beat', 'beat_benchmark_rate'),
  percentColumn('Median excess', 'Excess', 'median_excess_return_pct'),
  alphaColumn,
];

const DEFAULT_SORT = { label: 'Median excess', direction: 'desc' };
const FLAT_BAND_PCT = 0.5;

const toneOf = (value, flatBand = FLAT_BAND_PCT) => {
  if (value == null || Math.abs(Number(value.toFixed(1))) < flatBand) return 'text.secondary';
  return value > 0 ? 'success.main' : 'error.main';
};

const isSolid = (column, horizon) => (column.solid ? column.solid(horizon) : !horizon.thin);

const cellColor = (column, horizon) => {
  if (!isSolid(column, horizon)) return 'text.secondary';
  return column.toned ? toneOf(column.sortValue(horizon), column.flatBand) : 'text.primary';
};

const statSx = (column, horizon) => ({
  color: cellColor(column, horizon),
  fontWeight: column.solid?.(horizon) ? 600 : undefined,
});

const STICKY_SCREEN_SX = { position: 'sticky', left: 0, zIndex: 1, bgcolor: 'background.paper' };

const count = (value) => value.toLocaleString('en-US');
const plural = (value, noun) => `${count(value)} ${noun}${value === 1 ? '' : 's'}`;

const horizonOf = (cohort, sessions) => cohort.horizons.find((horizon) => horizon.horizon_sessions === sessions);

const sampleLines = (cohort, horizon) => {
  if (cohort.events === 0) return { primary: 'No picks', secondary: '' };
  const dropped = [
    horizon.skipped_missing_history > 0 && `${count(horizon.skipped_missing_history)} no price`,
    horizon.suppressed_overlapping > 0 && `${count(horizon.suppressed_overlapping)} overlapping`,
  ];
  if (horizon.sample_size === 0) {
    return {
      primary: horizon.pending_windows > 0 ? `${count(horizon.pending_windows)} pending` : 'No closed windows',
      secondary: [
        horizon.oldest_open_sessions != null && `oldest ${horizon.oldest_open_sessions} of ${horizon.horizon_sessions} sessions`,
        ...dropped,
      ].filter(Boolean).join(' · '),
    };
  }
  return {
    primary: `${count(horizon.sample_size)} closed · ${plural(horizon.signal_dates, 'date')}`,
    secondary: [
      `effective ${horizon.effective_dates.toFixed(1)}`,
      `${count(horizon.pending_windows)} pending`,
      ...dropped,
      horizon.excess_sample_size !== horizon.sample_size && `excess on ${count(horizon.excess_sample_size)}`,
    ].filter(Boolean).join(' · '),
  };
};

const sortRank = (cohort, horizon, column, value) => {
  if (cohort.events === 0) return 3;
  if (value == null) return 2;
  return isSolid(column, horizon) ? 0 : 1;
};

const sortCohorts = (cohorts, sessions, sort) => {
  const column = STAT_COLUMNS.find((candidate) => candidate.label === sort.label);
  const sign = sort.direction === 'asc' ? 1 : -1;
  return cohorts
    .map((cohort) => {
      const horizon = horizonOf(cohort, sessions);
      const value = column.sortValue(horizon);
      return { cohort, value, rank: sortRank(cohort, horizon, column, value) };
    })
    .sort((a, b) => a.rank - b.rank || (a.rank < 2 ? sign * (a.value - b.value) : 0))
    .map(({ cohort }) => cohort);
};

const sharedRange = (cohorts) => {
  const ranges = new Set(cohorts.map((cohort) => `${cohort.first_date} to ${cohort.last_date}`));
  return ranges.size === 1 ? [...ranges][0] : null;
};

// Phones get tighter cells and no idle sort arrows so the four stat columns fit without scrolling.
const TABLE_SX = {
  '& caption': { captionSide: 'top', px: 1, pt: 0, pb: 0.5 },
  '& .MuiTableCell-root': { px: { xs: 0.75, sm: 2 } },
  '& .MuiTableSortLabel-root:not(.Mui-active) .MuiTableSortLabel-icon': { display: { xs: 'none', sm: 'inline-block' } },
};
const VISUALLY_HIDDEN = {
  position: 'absolute',
  width: '1px',
  height: '1px',
  overflow: 'hidden',
  clip: 'rect(0 0 0 0)',
  whiteSpace: 'nowrap',
};
const CAPTION_SX = { display: 'block', color: 'text.secondary' };

const hasClosedWindow = (cohort) => cohort.horizons.some((horizon) => horizon.sample_size > 0);

// Null once any window in the section has closed at this horizon, so the table is the result.
const pendingSummary = (cohorts, sessions) => {
  const horizons = cohorts.map((cohort) => horizonOf(cohort, sessions));
  if (horizons.some((horizon) => horizon.sample_size > 0)) return null;
  const open = horizons.filter((horizon) => horizon.pending_windows > 0);
  const oldest = open.map((horizon) => horizon.oldest_open_sessions).filter((value) => value != null);
  return {
    note: cohorts.some(hasClosedWindow)
      ? `No ${sessions}-session window has closed yet. Nothing here is a result.`
      : 'No window has closed yet. Nothing here is a result.',
    pending: open.reduce((total, horizon) => total + horizon.pending_windows, 0),
    screens: open.length,
    oldest: oldest.length > 0 ? Math.max(...oldest) : null,
  };
};

function PendingStrip({ summary: { note, pending, screens, oldest }, sessions }) {
  const oldestText = oldest != null && `${oldest} of ${sessions} sessions`;
  return (
    <Alert severity="info" sx={{ '& .MuiAlert-message': { flexGrow: 1 } }}>
      <Box>{note}</Box>
      {pending > 0 && (
        <Typography variant="body2" sx={{ fontWeight: 600, mt: 0.5 }}>
          {[`${plural(pending, 'pick')} pending across ${plural(screens, 'screen')}`, oldestText && `oldest window ${oldestText}`]
            .filter(Boolean).join(' · ')}
        </Typography>
      )}
      {oldestText && (
        <LinearProgress
          variant="determinate"
          value={(100 * oldest) / sessions}
          aria-label={`Oldest window: ${oldestText}`}
          sx={{ mt: 1 }}
        />
      )}
    </Alert>
  );
}

function CohortRow({ cohort, sessions, showRange }) {
  const horizon = horizonOf(cohort, sessions);
  const toneSx = { color: horizon.thin ? 'text.secondary' : 'text.primary' };
  const sample = sampleLines(cohort, horizon);
  const alpha = alphaOf(horizon);
  const captions = [
    showRange && `${cohort.first_date} to ${cohort.last_date}`,
    cohort.retired && 'Retired',
    horizon.thin && horizon.sample_size > 0 && (horizon.sample_size < MINIMUM_SAMPLE ? 'Small sample' : 'Few dates'),
  ].filter(Boolean);

  return (
    <TableRow>
      <TableCell sx={{ ...toneSx, ...STICKY_SCREEN_SX, minWidth: { xs: 96, sm: 120 } }}>
        <Box component="span" sx={{ display: 'block', fontWeight: 600 }}>{cohort.name}</Box>
        {captions.map((caption) => (
          <Typography key={caption} variant="caption" component="span" sx={CAPTION_SX}>{caption}</Typography>
        ))}
        <Typography variant="caption" component="span" sx={{ ...CAPTION_SX, display: { xs: 'block', sm: 'none' } }}>
          {sample.primary}
        </Typography>
        {alpha != null && (
          <Typography
            variant="caption"
            component="span"
            sx={{ ...CAPTION_SX, display: { xs: 'block', sm: 'none' }, ...statSx(alphaColumn, horizon) }}
          >
            {`α ${formatPct(alpha)} a year`}
          </Typography>
        )}
      </TableCell>
      <TableCell sx={{ ...toneSx, ...WIDE_ONLY_SX, minWidth: 180 }}>
        {sample.primary}
        {sample.secondary && <Typography variant="caption" component="span" sx={CAPTION_SX}>{sample.secondary}</Typography>}
      </TableCell>
      {STAT_COLUMNS.map((column) => (
        <TableCell
          key={column.label}
          align="right"
          sx={{
            ...statSx(column, horizon),
            fontFamily: 'monospace',
            whiteSpace: 'nowrap',
            ...column.sx,
          }}
        >
          {column.value(horizon)}
        </TableCell>
      ))}
    </TableRow>
  );
}

const defaultView = (cohorts) => {
  const closedIn = (origin) => cohorts.some((cohort) => cohort.origin === origin && hasClosedWindow(cohort));
  // The horizon follows live results, else the first not-live section that has any.
  const fallbackOrigin = closedIn('live')
    ? null
    : ORIGIN_SECTIONS.find((section) => section.collapsed && closedIn(section.origin))?.origin;
  const visible = cohorts.filter((cohort) => cohort.origin === 'live' || cohort.origin === fallbackOrigin);
  const onlyShorterClosed = visible.some(hasClosedWindow) && !visible.some((cohort) => horizonOf(cohort, 20).sample_size > 0);
  return onlyShorterClosed ? 5 : 20;
};

function HeadingText({ id, title, badge, detail }) {
  return (
    <Box component="span" sx={{ display: 'block' }}>
      <Box component="span" sx={{ display: 'flex', alignItems: 'center', flexWrap: 'wrap', gap: 1 }}>
        <Typography id={`${id}-title`} component="span" variant="subtitle1" sx={{ fontWeight: 600 }}>{title}</Typography>
        {badge && <Chip id={`${id}-badge`} component="span" label={badge} size="small" variant="outlined" color="warning" />}
      </Box>
      {detail && <Typography id={`${id}-detail`} component="span" variant="caption" sx={CAPTION_SX}>{detail}</Typography>}
    </Box>
  );
}

// Accordion reads id and aria-controls off the props of its first child to build the panel, so that child
// has to accept them and pass them on to the button rather than be the h2 itself. The button and the h2 take
// their name from the title and badge alone; the detail sentence is the description.
function AccordionHeading({ title, badge, detail, ...toggleProps }) {
  const { id } = toggleProps;
  return (
    <Box component="h2" sx={{ m: 0 }}>
      <AccordionSummary
        expandIcon={<ExpandMoreIcon />}
        aria-labelledby={[`${id}-title`, badge && `${id}-badge`].filter(Boolean).join(' ')}
        aria-describedby={detail ? `${id}-detail` : undefined}
        {...toggleProps}
      >
        <HeadingText id={id} title={title} badge={badge} detail={detail} />
      </AccordionSummary>
    </Box>
  );
}

function SortableHeader({ column, sort, onSort }) {
  const active = column.label === sort.label;
  return (
    <TableCell align="right" sortDirection={active ? sort.direction : false} sx={column.sx}>
      <TableSortLabel active={active} direction={active ? sort.direction : 'desc'} onClick={() => onSort(column.label)} title={column.help}>
        <Box component="span" sx={(theme) => ({ [theme.breakpoints.down('sm')]: VISUALLY_HIDDEN })}>{column.label}</Box>
        <Box component="span" aria-hidden sx={{ display: { sm: 'none' } }}>{column.short}</Box>
      </TableSortLabel>
    </TableCell>
  );
}

function OriginSection({ market, section, cohorts, sessions, sort, onSort }) {
  const summary = pendingSummary(cohorts, sessions);
  const range = sharedRange(cohorts);
  const table = cohorts.length > 0 && (
    <TableContainer>
      <Table size="small" sx={TABLE_SX}>
        <caption>{[`${sessions}-session windows`, range].filter(Boolean).join(' · ')}</caption>
        <TableHead>
          <TableRow>
            <TableCell sx={STICKY_SCREEN_SX}>Screen</TableCell>
            <TableCell sx={WIDE_ONLY_SX}>Sample</TableCell>
            {STAT_COLUMNS.map((column) => <SortableHeader key={column.label} column={column} sort={sort} onSort={onSort} />)}
          </TableRow>
        </TableHead>
        <TableBody>
          {sortCohorts(cohorts, sessions, sort).map((cohort) => (
            <CohortRow key={`${cohort.preset}-${cohort.definition}`} cohort={cohort} sessions={sessions} showRange={!range} />
          ))}
        </TableBody>
      </Table>
    </TableContainer>
  );
  const sectionId = `scoreboard-${market}-${section.origin}`;
  const body = (
    <Stack spacing={1}>
      {summary && <PendingStrip summary={summary} sessions={sessions} />}
      {summary?.pending > 0 && table ? (
        <Box component="details">
          <Box component="summary" sx={{ cursor: 'pointer', typography: 'body2', color: 'text.secondary', py: 0.5 }}>
            {`All screens (${count(cohorts.length)})`}
          </Box>
          {table}
        </Box>
      ) : table}
    </Stack>
  );

  if (!section.collapsed) {
    return (
      <Paper component="section" elevation={0} sx={{ p: 1.5, border: '1px solid', borderColor: 'divider' }}>
        <Box component="h2" sx={{ m: 0, mb: 1 }}>
          <HeadingText id={sectionId} title={section.title} badge={section.badge} detail={section.detail} />
        </Box>
        {body}
      </Paper>
    );
  }
  if (cohorts.length === 0) return null;
  return (
    <Box component="section">
      {/* Open by default so readers find the not-live tables; each still folds. */}
      <Accordion defaultExpanded disableGutters elevation={0} sx={{ border: '1px solid', borderColor: 'divider' }}>
        <AccordionHeading
          title={section.title}
          badge={section.badge}
          detail={section.detail}
          id={`${sectionId}-toggle`}
          aria-controls={`${sectionId}-panel`}
        />
        <AccordionDetails sx={{ p: 1.5 }}>{body}</AccordionDetails>
      </Accordion>
    </Box>
  );
}

// Absent, failed or still loading, the card is left out: the scoreboard stands without it.
function FactorAttributionSection({ marketEntry }) {
  const { data } = useStaticFactorAttribution(marketEntry);
  const [sessions, setSessions] = useState(20);
  const result = data?.horizons?.[String(sessions)];
  if (!result) return null;
  return (
    <Paper component="section" elevation={0} sx={{ p: 1.5, border: '1px solid', borderColor: 'divider' }}>
      <FactorAttributionPanel
        title="Do Minervini picks beat the market after adjusting for risk?"
        horizons={HORIZONS}
        horizon={sessions}
        onHorizonChange={setSessions}
        data={result}
        factors={data.factors}
        picksNote={`Picks are the Minervini top 10 each session, ${data.replayed_through ? `replayed through ${data.replayed_through} and recorded by the site after` : 'recorded by the site'}`
          + `${data.picks_since ? `, counted from ${data.picks_since} through ${data.picks_through}` : ''}. Daily returns with no stop-loss.`
          + `${data.replayed_through ? ' Replayed picks come from a later universe (survivor bias), and a' : ' A'} stock that delists can drop out for lack of prices.`}
      />
    </Paper>
  );
}

export default function StaticScoreboardPage() {
  const manifestQuery = useStaticManifest();
  const { selectedMarket } = useStaticMarket();
  const marketEntry = resolveStaticMarketEntry(manifestQuery.data, selectedMarket);
  const scoreboardQuery = useStaticScoreboard(marketEntry);
  const [pickedSessions, setPickedSessions] = useState(null);
  const [sort, setSort] = useState(DEFAULT_SORT);
  const scoreboard = scoreboardQuery.data;

  if (manifestQuery.isLoading || scoreboardQuery.isLoading) {
    return <Box sx={{ display: 'flex', justifyContent: 'center', p: 6 }}><CircularProgress /></Box>;
  }
  if (scoreboardQuery.isError || !scoreboard) {
    return (
      <Stack spacing={1.5}>
        <Alert severity="info">The scoreboard is not available for {marketEntry.market} in this snapshot.</Alert>
        <FactorAttributionSection marketEntry={marketEntry} />
      </Stack>
    );
  }

  const defaultSessions = defaultView(scoreboard.cohorts);
  const sessions = pickedSessions ?? defaultSessions;
  const toggleSort = (label) => setSort((current) => (current.label === label
    ? { label, direction: current.direction === 'desc' ? 'asc' : 'desc' }
    : { label, direction: 'desc' }));

  return (
    <Stack spacing={1.5}>
      <Paper elevation={0} sx={{ p: 1.5, border: '1px solid', borderColor: 'divider' }}>
        <Typography component="h1" variant="h6">{marketEntry.display_name} scoreboard</Typography>
        <Typography variant="body2" sx={{ mb: 1 }}>How each preset screen&apos;s picks moved after they were published.</Typography>
        <Typography variant="body2" sx={{ fontWeight: 600, mb: 0.5 }}>
          {[
            `Recording since ${scoreboard.recording_since ?? '-'}`,
            scoreboard.scored_since && scoreboard.scored_since !== scoreboard.recording_since && `Scored since ${scoreboard.scored_since}`,
            `Ledger through ${scoreboard.ledger_through ?? '-'}`,
            plural(scoreboard.missing_sessions, 'missing session'),
          ].filter(Boolean).join(' · ')}
        </Typography>
        <Accordion disableGutters elevation={0} sx={{ bgcolor: 'transparent', '&::before': { display: 'none' } }}>
          <AccordionHeading title="How this is scored" id="scoreboard-method-toggle" aria-controls="scoreboard-method-panel" />
          <AccordionDetails sx={{ pt: 0 }}>
            <Box component="ul" sx={{ m: 0, pl: 2.5, typography: 'body2', color: 'text.secondary' }}>
              <li>Entry is the first open after publication. Exit is the close of the Nth session.</li>
              <li>A pick is a stock newly entering the screen. Stocks on the list on the first replayed or recorded day, or on a day the screen&apos;s definition or the Stage calculation changed, are not counted.</li>
              <li>A stock that returns after its window ends counts again.</li>
              <li>{`Except for alpha, returns are price only, in local currency, with no costs.${scoreboard.benchmark ? ` Excess is against ${scoreboard.benchmark}.` : ''}`}</li>
              <li>Prices are as the provider reports them, so an unadjusted split can appear as a false move. Medians limit the effect.</li>
              <li>Funds that match a screen are included.</li>
              <li>A stock counts once per screen until its window ends. A repeat that enters earlier is left out and shown as overlapping.</li>
              <li>Effective dates count each date by how many picks it holds, so one busy day counts as about one.</li>
              <li>Stocks that later delist can drop out as no price, which can flatter results.</li>
              <li>{`Alpha is the yearly return beyond what the daily moves of ${scoreboard.benchmark ?? 'the market'} explain (CAPM, no risk-free rate),`
                + ' holding each pick from the close of its entry day, open windows included. Its pick returns include dividends.'
                + " Most markets' benchmarks are price indices that leave dividends out, which raises alpha there by about beta × the index's dividend yield."
                + ' Bold values are significant at 95%.'}</li>
            </Box>
          </AccordionDetails>
        </Accordion>
      </Paper>
      <ToggleButtonGroup
        exclusive
        size="small"
        value={sessions}
        onChange={(_, next) => next && setPickedSessions(next)}
        aria-label="Horizon"
      >
        {HORIZONS.map((horizon) => <ToggleButton key={horizon} value={horizon}>{horizon} sessions</ToggleButton>)}
      </ToggleButtonGroup>
      {ORIGIN_SECTIONS.flatMap((section) => [
        <OriginSection
          // One key per market, so a market switch remounts the section and reopens it.
          key={`${marketEntry.market}-${section.origin}`}
          market={marketEntry.market}
          section={section}
          cohorts={scoreboard.cohorts.filter((cohort) => cohort.origin === section.origin)}
          sessions={sessions}
          sort={sort}
          onSort={toggleSort}
        />,
        // After the live table, ahead of the recovered ones; one key keeps its picks across markets.
        ...(section.origin === 'live' ? [<FactorAttributionSection key="factor" marketEntry={marketEntry} />] : []),
      ])}
    </Stack>
  );
}
