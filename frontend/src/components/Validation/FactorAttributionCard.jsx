import { useState } from 'react';
import { useQuery } from '@tanstack/react-query';
import {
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

import { getFactorAttribution } from '../../api/validation';
import { factorCopy } from './factorCopy';

const MODELS = [
  ['capm', 'CAPM'],
  ['ff3', 'FF3'],
  ['carhart4', 'Carhart'],
  ['ff5_mom', 'FF5+Mom'],
];
const HORIZONS = [5, 20];
const FACTOR_LABELS = {
  mkt_rf: 'Market',
  smb: 'Size (small caps)',
  // FF3 and Carhart use the three-factor file's SMB; same factor, other construction.
  smb3: 'Size (small caps)',
  hml: 'Value',
  rmw: 'Profitability',
  cma: 'Investment',
  mom: 'Momentum',
};
const EMPTY_STATES = {
  unsupported_market: () => ['US only', 'Factor attribution uses Ken French US factors, so it covers US picks only.'],
  unsupported_source: () => ['Not available for this source', 'Factor attribution covers scan picks and replay picks.'],
  no_picks: () => ['No picks yet', 'No stored pick of this source has been held at this horizon.'],
  no_factor_data: () => ['No factor data yet', 'Ken French factors have not been downloaded yet. They refresh weekly.'],
  // Only days after the factor data can still gain coverage, so wait only if they can reach 30.
  insufficient_overlap: (data) => (data.days_after_factors > 0 && data.fit_days + data.days_after_factors >= 30 ? [
    'Waiting for factor data',
    `${data.fit_days} of ${data.n_days} portfolio days have Ken French data`
      + `${data.factors_through ? ` through ${data.factors_through}` : ''}; the fit needs 30.`
      + ' Ken French posts new data about once a month.',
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
const formatPct = (value) => `${value > 0 ? '+' : ''}${value.toFixed(1)}%`;
const annualizedPct = (daily) => ((1 + daily) ** TRADING_DAYS_PER_YEAR - 1) * 100;

function AlphaHeadline({ fit }) {
  // The t-stat is on the daily intercept, so compound the daily interval's ends.
  const halfWidth = Math.abs((1.96 * fit.alpha_daily) / fit.alpha_t);
  const significant = Math.abs(fit.alpha_t) >= 1.96;
  const verdict = !significant
    ? 'not distinguishable from 0'
    : `significantly ${fit.alpha_annualized_pct > 0 ? 'above' : 'below'} 0`;
  return (
    <Box>
      <Typography variant="caption" color="text.secondary">
        Alpha beyond the factors
      </Typography>
      <Stack direction="row" spacing={1} sx={{ alignItems: 'baseline', flexWrap: 'wrap' }}>
        <Typography variant="h5" sx={{ fontWeight: 700 }}>
          {`${formatPct(fit.alpha_annualized_pct)}/yr`}
        </Typography>
        <Typography variant="body2" color={significant ? 'text.primary' : 'text.secondary'}>
          {Number.isFinite(halfWidth)
            ? `95% range ${formatPct(annualizedPct(fit.alpha_daily - halfWidth))} to ${formatPct(annualizedPct(fit.alpha_daily + halfWidth))}, ${verdict} (t ${fit.alpha_t.toFixed(2)})`
            : `${verdict} (t ${fit.alpha_t.toFixed(2)})`}
        </Typography>
      </Stack>
    </Box>
  );
}

function LoadingBars({ fit }) {
  const rows = Object.entries(fit.loadings).map(([name, loading]) => {
    const se = Math.abs(loading / fit.t_stats[name]);
    return { name, loading, t: fit.t_stats[name], se: Number.isFinite(se) ? se : 0 };
  });
  const extent = Math.max(1, ...rows.map(({ loading, se }) => Math.abs(loading) + 2 * se));
  const position = (value) => `${50 + (value / extent) * 50}%`;
  return (
    <Stack spacing={0.75} aria-label="Factor loadings">
      {rows.map(({ name, loading, t, se }) => {
        const significant = Math.abs(t) >= 2;
        return (
          <Box
            key={name}
            sx={{ display: 'grid', gridTemplateColumns: { xs: '110px 1fr 120px', md: '150px 1fr 170px' }, gap: 1, alignItems: 'center' }}
          >
            <Typography variant="body2">{FACTOR_LABELS[name] ?? name}</Typography>
            <Box sx={{ position: 'relative', height: 18 }}>
              <Box sx={{ position: 'absolute', left: '50%', top: 0, bottom: 0, width: '1px', bgcolor: 'divider' }} />
              <Box
                sx={{
                  position: 'absolute',
                  top: 4,
                  height: 10,
                  left: position(Math.min(0, loading)),
                  width: `${(Math.abs(loading) / extent) * 50}%`,
                  bgcolor: significant ? 'primary.main' : 'action.disabled',
                  borderRadius: 0.5,
                }}
              />
              <Box
                sx={{
                  position: 'absolute',
                  top: 3,
                  height: 12,
                  left: position(loading - 2 * se),
                  width: `${((4 * se) / extent) * 50}%`,
                  borderLeft: 2,
                  borderRight: 2,
                  borderColor: 'text.secondary',
                  '&::before': {
                    content: '""',
                    position: 'absolute',
                    left: 0,
                    right: 0,
                    top: 5,
                    height: 2,
                    bgcolor: 'text.secondary',
                  },
                }}
              />
            </Box>
            <Stack direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
              <Typography variant="body2" sx={{ fontWeight: 600 }}>
                {`${loading.toFixed(2)} (t ${t.toFixed(1)})`}
              </Typography>
              {significant && <Chip size="small" variant="outlined" color="primary" label="significant" />}
            </Stack>
          </Box>
        );
      })}
    </Stack>
  );
}

export function FactorAttributionBody({ data, model, onModelChange, factors }) {
  if (data.status !== 'ok') {
    const [title, detail] = EMPTY_STATES[data.status]?.(data) ?? [data.status, ''];
    return (
      <Box sx={{ py: 1 }}>
        <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
          {title}
        </Typography>
        <Typography variant="body2" color="text.secondary">
          {detail}
        </Typography>
      </Box>
    );
  }
  const fit = data.fits.find((item) => item.model === model) ?? data.fits[data.fits.length - 1];
  return (
    <Stack spacing={1.5}>
      <ToggleButtonGroup
        exclusive
        size="small"
        aria-label="Factor model"
        value={fit.model}
        onChange={(_, value) => value && onModelChange(value)}
      >
        {MODELS.filter(([value]) => data.fits.some((item) => item.model === value)).map(([value, label]) => (
          <ToggleButton key={value} value={value}>{label}</ToggleButton>
        ))}
      </ToggleButtonGroup>
      <AlphaHeadline fit={fit} />
      <Box>
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
          Exposures (bars are loadings, whiskers ±2 standard errors)
        </Typography>
        <LoadingBars fit={fit} />
      </Box>
      <Typography variant="body2">
        {`Factors explain ${Math.round(fit.r_squared * 100)}% of daily return swings.`}
      </Typography>
      <Typography variant="caption" color="text.secondary">
        {`${fit.n_days} days, ${data.avg_holdings} holdings a day on average, ${factorCopy(factors).coverage(data)}`}
      </Typography>
    </Stack>
  );
}

export default function FactorAttributionCard({ sourceKind, market }) {
  const [horizon, setHorizon] = useState(20);
  const [model, setModel] = useState('ff5_mom');
  const { data, isLoading, error } = useQuery({
    queryKey: ['factorAttribution', sourceKind, market, horizon],
    queryFn: () => getFactorAttribution(sourceKind, market, horizon),
    staleTime: 5 * 60_000,
  });

  return (
    <Card variant="outlined">
      <CardContent>
        <Stack spacing={1.5}>
          <Stack direction={{ xs: 'column', md: 'row' }} spacing={1} sx={{ justifyContent: 'space-between' }}>
            <Box>
              <Typography variant="subtitle2" sx={{ fontWeight: 700 }}>
                Factor Attribution
              </Typography>
              <Typography variant="caption" color="text.secondary">
                {`Every stored pick held ${horizon} sessions as one daily portfolio, regressed on Fama-French factors.`}
              </Typography>
            </Box>
            <ToggleButtonGroup
              exclusive
              size="small"
              aria-label="Factor horizon"
              value={horizon}
              onChange={(_, value) => value && setHorizon(value)}
            >
              {HORIZONS.map((value) => (
                <ToggleButton key={value} value={value}>{value}S</ToggleButton>
              ))}
            </ToggleButtonGroup>
          </Stack>
          {isLoading && (
            <Box display="flex" justifyContent="center" py={2}>
              <CircularProgress size={24} />
            </Box>
          )}
          {error && <Alert severity="error">Failed to load factor attribution: {error.message}</Alert>}
          {data && <FactorAttributionBody data={data} model={model} onModelChange={setModel} />}
          <Typography variant="caption" color="text.secondary">
            Daily returns without the stop-loss the stats above apply. Picks come from today&apos;s universe
            (survivor bias). US only.
          </Typography>
        </Stack>
      </CardContent>
    </Card>
  );
}
