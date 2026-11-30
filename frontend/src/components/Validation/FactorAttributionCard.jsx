import { useId, useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
  Accordion,
  AccordionDetails,
  AccordionSummary,
  Alert,
  Box,
  Card,
  CardContent,
  Chip,
  CircularProgress,
  Stack,
  ToggleButton,
  ToggleButtonGroup,
  Typography,
} from '@mui/material';
import { alpha } from '@mui/material/styles';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';

import { getFactorAttribution } from '../../api/validation';
import FactorGrowthChart from './FactorGrowthChart';
import { factorCopy } from './factorCopy';

// Each model adds factors to the one before it; the academic name is the tooltip.
const MODELS = [
  ['capm', 'Market only', 'CAPM'],
  ['ff3', '+ Size & value', 'Fama-French three-factor'],
  ['carhart4', '+ Momentum', 'Carhart four-factor'],
  ['ff5_mom', 'All six', 'Fama-French five-factor plus momentum'],
];
// What a positive and a negative loading mean, as a row phrase and as a noun for the summary.
const FACTORS = {
  mkt_rf: { label: 'Market', phrase: ['moves with the market', 'moves against the market'], noun: ['market', 'inverse-market'] },
  smb: { label: 'Size', phrase: ['behaves like small caps', 'leans large'], noun: ['small-cap', 'large-cap'] },
  hml: { label: 'Value', phrase: ['leans cheap (value) stocks', 'leans pricey (growth) stocks'], noun: ['value', 'growth'] },
  rmw: { label: 'Profitability', phrase: ['leans highly profitable firms', 'leans less profitable firms'], noun: ['profitability', 'low-profitability'] },
  cma: { label: 'Investment', phrase: ['leans firms that invest conservatively', 'leans fast-expanding firms'], noun: ['conservative-investment', 'fast-expansion'] },
  mom: { label: 'Momentum', phrase: ['rides recent winners', 'leans recent losers'], noun: ['momentum', 'reversal'] },
};
// FF3 and Carhart use the three-factor file's SMB; same factor, other construction.
FACTORS.smb3 = FACTORS.smb;
const HORIZONS = [5, 20];
const SOURCE_PICKS = { scan_pick: 'scan picks', replay_pick: 'Minervini replay picks' };
const EMPTY_STATES = {
  unsupported_market: () => ['US only', 'Factor attribution uses Ken French US factors, so it covers US picks only.'],
  unsupported_source: () => ['Not available for this source', 'Factor attribution covers scan picks and replay picks.'],
  no_picks: () => ['No picks yet', 'No stored pick of this source has been held at this horizon.'],
  no_factor_data: () => ['No factor data yet', 'Ken French factors have not been downloaded yet. They refresh weekly.'],
  // Only days after the factor data can still gain coverage, so wait only if they can reach 30.
  insufficient_overlap: (data, copy) => (data.days_after_factors > 0 && data.fit_days + data.days_after_factors >= 30 ? [
    'Waiting for factor data',
    `${data.fit_days} of ${data.n_days} portfolio days have ${copy.data}`
      + `${data.factors_through ? ` through ${data.factors_through}` : ''}; the fit needs 30.${copy.refresh}`,
  ] : [
    'Sample too short',
    `${data.fit_days} of ${data.n_days} portfolio days have every factor; the fit needs 30.`,
  ]),
  degenerate_fit: (data) => [
    'No stable fit',
    `${data.fit_days} days have every factor, but the regression has no finite answer,`
      + ' as when the portfolio barely moves.',
  ],
};

const TRADING_DAYS_PER_YEAR = 252;
// The 95% two-sided cutoff, for alpha and every exposure alike.
const SIGNIFICANT_T = 1.96;
const annualizedPct = (daily) => ((1 + daily) ** TRADING_DAYS_PER_YEAR - 1) * 100;
// A true minus sign, and no sign on a value that rounds to zero.
const signed = (value, digits, plus = '') => {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return `${value < 0 ? '−' : plus}${text}`;
};
const formatPct = (value) => `${signed(value, 1, '+')}%`;

const drivers = (fit) => Object.entries(fit.loadings)
  .map(([name, loading]) => {
    const factor = FACTORS[name] ?? { label: name, phrase: ['', ''], noun: [name, name] };
    const side = loading < 0 ? 1 : 0;
    const t = fit.t_stats[name];
    return { name, loading, t, significant: Math.abs(t) >= SIGNIFICANT_T, label: factor.label, phrase: factor.phrase[side], noun: factor.noun[side] };
  })
  .sort((a, b) => Math.abs(b.loading) - Math.abs(a.loading));

// The rows run by loading, so the bars shrink down the list. The sentence names the tilts by |t|
// instead: a loading's size depends on how much its factor moves, and a quiet factor's can dwarf the market's.
function summary(fit, rows) {
  const tilts = rows
    .filter((row) => row.significant)
    .sort((a, b) => Math.abs(b.t) - Math.abs(a.t))
    .slice(0, 2)
    .map((row) => row.noun)
    .join(' and ');
  const significant = Math.abs(fit.alpha_t) >= SIGNIFICANT_T;
  if (!tilts) {
    // Alpha is against the exposures' prediction, so picks that lost money can still beat it.
    return significant
      ? `No factor stands out, and the picks ${fit.alpha_daily > 0 ? 'beat' : 'trailed'} what their exposures predict, by more than noise.`
      : 'No factor stands out, and the gap is within noise.';
  }
  if (!significant) return `${fit.r_squared >= 0.5 ? 'Mostly' : 'Partly'} explained by ${tilts} exposure; the gap is within noise.`;
  return `${fit.alpha_daily > 0 ? 'Beat' : 'Trailed'} what ${tilts} exposure explains, by more than noise.`;
}

function RangeBar({ estimate, low, high }) {
  const min = Math.min(low, 0);
  const max = Math.max(high, 0);
  const pad = (max - min) * 0.06 || 1;
  const at = (value) => `${((value - min + pad) / (max - min + 2 * pad)) * 100}%`;
  return (
    <Box aria-hidden sx={{ position: 'relative', height: 34, maxWidth: 520 }}>
      <Box sx={{ position: 'absolute', left: 0, right: 0, top: 9, height: 2, bgcolor: 'divider' }} />
      <Box
        sx={(theme) => ({
          position: 'absolute',
          top: 6,
          height: 8,
          left: at(low),
          width: `${((high - low) / (max - min + 2 * pad)) * 100}%`,
          bgcolor: alpha(theme.palette.primary.main, 0.35),
          borderRadius: 1,
        })}
      />
      <Box sx={{ position: 'absolute', top: 1, height: 18, width: 2, left: at(0), transform: 'translateX(-1px)', bgcolor: 'text.primary' }} />
      <Typography variant="caption" color="text.secondary" sx={{ position: 'absolute', top: 19, left: at(0), transform: 'translateX(-50%)' }}>
        0%
      </Typography>
      <Box
        sx={{
          position: 'absolute',
          top: 3,
          width: 14,
          height: 14,
          left: at(estimate),
          transform: 'translateX(-50%)',
          borderRadius: '50%',
          bgcolor: 'primary.main',
          border: 2,
          borderColor: 'background.paper',
        }}
      />
    </Box>
  );
}

function Verdict({ fit, rows }) {
  const significant = Math.abs(fit.alpha_t) >= SIGNIFICANT_T;
  // The t-stat is on the daily intercept, so compound the daily interval's ends.
  const halfWidth = Math.abs((SIGNIFICANT_T * fit.alpha_daily) / fit.alpha_t);
  const [low, high] = [annualizedPct(fit.alpha_daily - halfWidth), annualizedPct(fit.alpha_daily + halfWidth)];
  return (
    <Stack spacing={0.75}>
      <Typography variant="caption" color="text.secondary">
        Alpha: the yearly return beyond what risk exposure explains
      </Typography>
      <Stack direction="row" sx={{ alignItems: 'center', flexWrap: 'wrap', columnGap: 1, rowGap: 0.5 }}>
        <Typography component="p" variant="h4" sx={{ fontWeight: 700, lineHeight: 1.1, fontVariantNumeric: 'tabular-nums' }}>
          {formatPct(fit.alpha_annualized_pct)}
        </Typography>
        <Typography variant="body2" color="text.secondary">a year</Typography>
        <Chip
          size="small"
          variant="outlined"
          label={significant ? 'Significant' : 'Not significant'}
          color={!significant ? 'default' : fit.alpha_daily > 0 ? 'success' : 'error'}
        />
      </Stack>
      {Number.isFinite(halfWidth) && (
        <>
          <RangeBar estimate={fit.alpha_annualized_pct} low={low} high={high} />
          <Typography variant="caption" color="text.secondary">
            {`95% range ${formatPct(low)} to ${formatPct(high)} a year`}
          </Typography>
        </>
      )}
      <Typography variant="body1">{summary(fit, rows)}</Typography>
    </Stack>
  );
}

function DriverRow({ row, extent }) {
  const width = `${(Math.abs(row.loading) / extent) * 50}%`;
  return (
    <Box
      component="li"
      sx={{
        display: 'grid',
        gridTemplateColumns: { xs: 'minmax(0, 1fr) auto', sm: 'minmax(0, 5fr) minmax(0, 4fr) 92px' },
        gridTemplateAreas: { xs: '"label value" "bar bar"', sm: '"label bar value"' },
        columnGap: 1.5,
        rowGap: 0.5,
        alignItems: 'center',
      }}
    >
      <Box sx={{ gridArea: 'label' }}>
        <Typography component="span" variant="body2" sx={{ fontWeight: 600 }}>{row.label}</Typography>
        {' '}
        <Typography component="span" variant="body2" color="text.secondary">{row.phrase}</Typography>
      </Box>
      <Box sx={{ gridArea: 'bar', position: 'relative', height: 10 }}>
        <Box sx={{ position: 'absolute', left: '50%', top: -2, bottom: -2, width: '1px', bgcolor: 'divider' }} />
        <Box
          sx={(theme) => ({
            position: 'absolute',
            top: 1,
            height: 8,
            width,
            ...(row.loading < 0 ? { right: '50%', borderRadius: '4px 0 0 4px' } : { left: '50%', borderRadius: '0 4px 4px 0' }),
            bgcolor: row.significant ? theme.palette.primary.main : alpha(theme.palette.primary.main, 0.3),
          })}
        />
      </Box>
      <Box sx={{ gridArea: 'value', whiteSpace: 'nowrap', textAlign: 'right' }}>
        <Typography component="span" variant="body2" sx={{ fontWeight: 600 }}>{signed(row.loading, 2)}</Typography>
        {' '}
        <Typography component="span" variant="caption" color="text.secondary">{`t ${signed(row.t, 1)}`}</Typography>
      </Box>
    </Box>
  );
}

function Drivers({ fit, rows }) {
  const extent = Math.max(1, ...rows.map((row) => Math.abs(row.loading)));
  return (
    <Stack spacing={1}>
      <Stack direction="row" sx={{ justifyContent: 'space-between', alignItems: 'baseline', flexWrap: 'wrap', columnGap: 1 }}>
        <Typography component="h3" variant="subtitle2" sx={{ fontWeight: 700 }}>What drives the returns</Typography>
        <Typography variant="caption" color="text.secondary">
          {`Explains ${Math.round(fit.r_squared * 100)}% of daily moves`}
        </Typography>
      </Stack>
      <Stack component="ul" spacing={1} aria-label="Factor exposures" sx={{ m: 0, p: 0, listStyle: 'none' }}>
        {rows.map((row) => <DriverRow key={row.name} row={row} extent={extent} />)}
      </Stack>
      <Typography variant="caption" color="text.secondary">
        A loading of 1 moves one for one with the factor. Solid bars are significant (|t| ≥ 1.96); faded bars could be noise.
      </Typography>
    </Stack>
  );
}

function Method({ data, fit, horizon, factors, picksNote, onModelChange }) {
  const copy = factorCopy(factors);
  const id = useId();
  const models = MODELS.filter(([value]) => data.fits.some((item) => item.model === value));
  return (
    <Accordion disableGutters elevation={0} sx={{ bgcolor: 'transparent', borderTop: 1, borderColor: 'divider', '&::before': { display: 'none' } }}>
      {/* Accordion names its panel region from these two props. */}
      <AccordionSummary expandIcon={<ExpandMoreIcon />} id={`${id}-toggle`} aria-controls={`${id}-panel`} sx={{ px: 0 }}>
        <Typography component="span" variant="subtitle2" sx={{ fontWeight: 700 }}>How this is calculated</Typography>
      </AccordionSummary>
      <AccordionDetails sx={{ px: 0, pt: 0 }}>
        <Stack spacing={1.5}>
          {models.length > 1 && (
            <Box>
              <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>Factors in the model</Typography>
              <ToggleButtonGroup
                exclusive
                size="small"
                aria-label="Factor model"
                value={fit.model}
                onChange={(_, value) => value && onModelChange(value)}
                sx={{ flexWrap: 'wrap' }}
              >
                {models.map(([value, label, academic]) => (
                  <ToggleButton key={value} value={value} title={academic}>{label}</ToggleButton>
                ))}
              </ToggleButtonGroup>
            </Box>
          )}
          <Box component="ul" sx={{ m: 0, pl: 2.5, typography: 'body2', color: 'text.secondary', '& li + li': { mt: 0.5 } }}>
            <li>
              {`Every pick is held ${horizon} sessions. The picks held each day form one equal-weight portfolio, and its daily return`
                + `${copy.excess} is regressed on ${copy.regressedOn}${models.length > 1 ? '' : ' (CAPM)'}.`}
            </li>
            <li>{`${fit.n_days} trading days, ${data.avg_holdings} holdings a day on average. Uses ${copy.coverage(data)}`}</li>
            <li>
              Alpha is the regression&apos;s intercept, compounded to a year. Alpha and each exposure count as significant when
              their Newey-West t-statistic is at least 1.96 in size, the 95% level.
            </li>
            <li>{picksNote}</li>
          </Box>
        </Stack>
      </AccordionDetails>
    </Accordion>
  );
}

function FactorAttributionBody({ data, model, onModelChange, horizon, factors, picksNote }) {
  if (data.status !== 'ok') {
    const [title, detail] = EMPTY_STATES[data.status]?.(data, factorCopy(factors)) ?? [data.status, ''];
    return (
      <Box>
        <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
          {title}
        </Typography>
        <Typography variant="body2" color="text.secondary">
          {detail}
        </Typography>
      </Box>
    );
  }
  // The richest model is last, and the default.
  const fit = data.fits.find((item) => item.model === model) ?? data.fits[data.fits.length - 1];
  const rows = drivers(fit);
  // Files written before growth have none, and a chart needs every line on every day.
  const days = data.growth?.dates.length ?? 0;
  return (
    <Stack spacing={2.5}>
      <Verdict fit={fit} rows={rows} />
      {days > 0 && fit.expected?.length === days && <FactorGrowthChart growth={data.growth} expected={fit.expected} />}
      <Drivers fit={fit} rows={rows} />
      <Method data={data} fit={fit} horizon={horizon} factors={factors} picksNote={picksNote} onModelChange={onModelChange} />
    </Stack>
  );
}

// The live card and the static scoreboard share this, each with its own holding periods and picks note.
export function FactorAttributionPanel({
  title, horizons, horizon, onHorizonChange, data, factors, picksNote, loading = false, error = null,
}) {
  const [model, setModel] = useState(null);
  return (
    <Stack spacing={2}>
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ justifyContent: 'space-between', alignItems: { sm: 'flex-start' } }}>
        <Box>
          <Typography component="h2" variant="subtitle1" sx={{ fontWeight: 700, lineHeight: 1.3 }}>{title}</Typography>
          <Typography variant="caption" color="text.secondary">
            {`Each pick held ${horizon} sessions, compared with what its risk exposure predicts.`}
          </Typography>
        </Box>
        <ToggleButtonGroup
          exclusive
          size="small"
          aria-label="Holding period"
          value={horizon}
          onChange={(_, value) => value && onHorizonChange(value)}
          sx={{ flexShrink: 0 }}
        >
          {horizons.map((value) => <ToggleButton key={value} value={value}>{`${value} sessions`}</ToggleButton>)}
        </ToggleButtonGroup>
      </Stack>
      {loading && (
        <Box display="flex" justifyContent="center" py={2}>
          <CircularProgress size={24} />
        </Box>
      )}
      {error && <Alert severity="error">{`Failed to load factor attribution: ${error.message}`}</Alert>}
      {data && (
        <FactorAttributionBody
          data={data}
          model={model}
          onModelChange={setModel}
          horizon={horizon}
          factors={factors}
          picksNote={picksNote}
        />
      )}
    </Stack>
  );
}

export default function FactorAttributionCard({ sourceKind, market }) {
  const [horizon, setHorizon] = useState(20);
  const { data, isLoading, error } = useQuery({
    queryKey: ['factorAttribution', sourceKind, market, horizon],
    queryFn: () => getFactorAttribution(sourceKind, market, horizon),
    staleTime: 5 * 60_000,
  });

  return (
    <Card variant="outlined">
      <CardContent>
        <FactorAttributionPanel
          title={`Do ${SOURCE_PICKS[sourceKind] ?? 'these picks'} beat the market after adjusting for risk?`}
          horizons={HORIZONS}
          horizon={horizon}
          onHorizonChange={setHorizon}
          data={data}
          loading={isLoading}
          error={error}
          // Replay picks are chosen from today's universe; scan picks were recorded on their day.
          picksNote={`Daily returns without the stop-loss the stats above apply.${sourceKind === 'replay_pick' ? " Picks come from today's universe (survivor bias)." : ''} US only.`}
        />
      </CardContent>
    </Card>
  );
}
