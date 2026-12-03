import { Fragment, memo, useMemo } from 'react';
import { Box, Chip, Grid, Paper, Typography, useTheme } from '@mui/material';
import {
  Area,
  AreaChart,
  CartesianGrid,
  PolarAngleAxis,
  RadialBar,
  RadialBarChart,
  ReferenceDot,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { format, parseISO } from 'date-fns';

// Stance band -> color. Mirrors the backend rubric ordering (high score = green).
const STANCE_COLORS = {
  'Power Trend': '#2e7d32',
  'Confirmed Uptrend': '#66bb6a',
  'Uptrend Under Pressure': '#f9a825',
  'Downtrend/Caution': '#ef6c00',
  'Correction — In Cash': '#c62828',
};

// Follow-through days use the theme accent: a marker, not a gain/loss state.
// A failed FTD is a hollow ring, so it reads apart from an FTD without color.
const FTD_COLOR = 'primary.main';
const FAILED_FTD_COLOR = 'error.main';

function stanceColor(stance) {
  return STANCE_COLORS[stance] || '#9e9e9e';
}

// Rows stored before the market cycle existed have no cycle_state.
function cycleLabel({ cycle_state: state, rally_day: rallyDay, follow_through_date: ftdDate }) {
  if (state === 'rally_attempt') return `Rally attempt, day ${rallyDay}`;
  if (state === 'correction') return 'Correction';
  if (state === 'uptrend') return ftdDate ? `Uptrend (FTD ${ftdDate})` : 'Uptrend';
  return null;
}

// Only a flag the backend set to true is shown; null means unknown, not healthy.
function divergenceText(divergence) {
  if (divergence?.flagged !== true) return null;
  const {
    index_off_high_pct: offHigh,
    above_sma200_pct: above200,
    new_high_52week_count: highs,
    new_low_52week_count: lows,
  } = divergence;
  const lowsLead = lows > highs ? `, ${lows} new lows vs ${highs} new highs` : '';
  return `Divergence: index ${fmt(Math.abs(offHigh), 1)}% off high, ${fmt(above200, 0)}% of stocks above 200-day${lowsLead}`;
}

// The backend counts template entries over this many sessions after the FTD.
const FTD_TEMPLATE_SESSIONS = 5;

function templateEntriesText({
  new_template_entries: entries,
  template_entry_sessions: known,
  template_window_sessions: window,
}) {
  if (entries == null) return null;
  const counted = `${entries} new template ${entries === 1 ? 'entry' : 'entries'}`;
  if (known === FTD_TEMPLATE_SESSIONS) return `${counted} in ${FTD_TEMPLATE_SESSIONS} sessions`;
  const soFar = window < FTD_TEMPLATE_SESSIONS ? ' so far' : '';
  // Sessions whose breadth count is unknown (e.g. stored before the column existed).
  return known === window
    ? `${counted} (${window} of ${FTD_TEMPLATE_SESSIONS} sessions${soFar})`
    : `${counted} (counted on ${known} of ${window} sessions${soFar})`;
}

function ftdQualityText(quality) {
  if (!quality) return null;
  const parts = [
    quality.near_high_share != null
      && `${fmt(quality.near_high_share * 100, 0)}% of 4% gainers near highs (${quality.up_4pct_near_high_count} of ${quality.stocks_up_4pct})`,
    templateEntriesText(quality),
  ].filter(Boolean);
  if (!parts.length) return null;
  return `FTD ${format(parseISO(quality.ftd_date), 'M/d')}: ${parts.join(' · ')}`;
}

function humanize(key) {
  return key.replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
}

function fmt(value, digits = 2) {
  if (value == null || Number.isNaN(value)) return '-';
  return Number(value).toLocaleString(undefined, {
    maximumFractionDigits: digits,
    minimumFractionDigits: digits,
  });
}

function TimelineTooltip({ active, payload }) {
  if (!active || !payload?.length) return null;
  const point = payload[0].payload;
  const cycle = cycleLabel(point);
  return (
    <Paper elevation={3} sx={{ p: 1 }}>
      <Typography variant="caption" sx={{ display: 'block', fontWeight: 600 }}>
        {point.date}
      </Typography>
      <Typography variant="caption" sx={{ display: 'block', fontFamily: 'monospace' }}>
        {fmt(point.exposure_score, 0)} · {point.stance}
      </Typography>
      {cycle && (
        <Typography variant="caption" color="text.secondary" sx={{ display: 'block' }}>
          {cycle}
        </Typography>
      )}
      {point.follow_through && (
        <Typography variant="caption" sx={{ display: 'block', color: FTD_COLOR, fontWeight: 600 }}>
          ● follow-through day
        </Typography>
      )}
      {point.failed_ftd && (
        <Typography variant="caption" sx={{ display: 'block', color: FAILED_FTD_COLOR, fontWeight: 600 }}>
          ○ failed follow-through day
        </Typography>
      )}
    </Paper>
  );
}

function MarketHealthExposure({ exposure }) {
  const { palette } = useTheme();
  const color = stanceColor(exposure?.stance);

  const history = useMemo(
    () =>
      (exposure?.history || []).map((point) => ({
        ...point,
        label: (() => {
          try {
            return format(parseISO(point.date), 'MMM d');
          } catch {
            return point.date;
          }
        })(),
      })),
    [exposure?.history],
  );

  // The "why": every score contribution except the starting base.
  const contributions = useMemo(
    () => Object.entries(exposure?.components || {}).filter(([key]) => key !== 'base'),
    [exposure?.components],
  );

  const ftdPoints = useMemo(() => history.filter((p) => p.follow_through), [history]);
  const failedFtdPoints = useMemo(() => history.filter((p) => p.failed_ftd), [history]);

  if (!exposure) {
    return (
      <Paper elevation={0} sx={{ p: 2, mb: 2, border: '1px solid', borderColor: 'divider' }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 600, fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px', mb: 0.5 }}>
          Market Health &amp; Exposure
        </Typography>
        <Typography variant="body2" color="text.secondary">
          No exposure data yet. It is computed daily after the breadth step (or run the backfill).
        </Typography>
      </Paper>
    );
  }

  const score = exposure.exposure_score;
  const breadthNotes = [
    [divergenceText(exposure.breadth_divergence), 'warning.main'],
    [ftdQualityText(exposure.ftd_quality), 'text.secondary'],
  ].filter(([text]) => text);

  return (
    <Paper elevation={0} sx={{ p: 1.5, mb: 2, border: '1px solid', borderColor: 'divider' }}>
      <Box sx={{ display: 'flex', alignItems: 'baseline', justifyContent: 'space-between', mb: 1 }}>
        <Typography variant="subtitle1" sx={{ fontWeight: 600, fontSize: '13px', textTransform: 'uppercase', letterSpacing: '0.5px' }}>
          Market Health &amp; Exposure
        </Typography>
        <Typography variant="caption" color="text.secondary" sx={{ fontFamily: 'monospace', fontSize: '11px' }}>
          {exposure.date} · {exposure.benchmark_symbol || ''}
        </Typography>
      </Box>

      <Grid container spacing={2}>
        {/* Left: gauge + stance + readout */}
        <Grid item xs={12} md={4}>
          <Box sx={{ position: 'relative', height: 150 }}>
            <ResponsiveContainer width="100%" height="100%">
              <RadialBarChart
                innerRadius="72%"
                outerRadius="100%"
                startAngle={180}
                endAngle={0}
                data={[{ value: score, fill: color }]}
              >
                <PolarAngleAxis type="number" domain={[0, 100]} tick={false} />
                <RadialBar background dataKey="value" cornerRadius={6} />
              </RadialBarChart>
            </ResponsiveContainer>
            <Box sx={{ position: 'absolute', inset: 0, top: '28%', display: 'flex', flexDirection: 'column', alignItems: 'center', pointerEvents: 'none' }}>
              <Typography sx={{ fontSize: 34, fontWeight: 800, lineHeight: 1, color }}>
                {fmt(score, 0)}
              </Typography>
              <Typography variant="caption" color="text.secondary">/ 100 exposure</Typography>
            </Box>
          </Box>

          <Box sx={{ textAlign: 'center', mt: 0.5 }}>
            <Chip label={exposure.stance} size="small" sx={{ bgcolor: color, color: palette.getContrastText(color), fontWeight: 600 }} />
          </Box>

          <Box sx={{ mt: 1.5, display: 'grid', gridTemplateColumns: '1fr 1fr', rowGap: 0.5, columnGap: 1 }}>
            {[
              ['Distribution days', exposure.distribution_day_count],
              ['Trend', exposure.trend || '-'],
              ['Market cycle', cycleLabel(exposure) || '-'],
              ['VIX', exposure.vix != null ? fmt(exposure.vix, 1) : '-'],
            ].map(([label, value]) => (
              <Fragment key={label}>
                <Typography variant="caption" color="text.secondary">{label}</Typography>
                <Typography variant="caption" sx={{ fontFamily: 'monospace', textAlign: 'right', fontWeight: 600 }}>
                  {value}
                </Typography>
              </Fragment>
            ))}
          </Box>

          {breadthNotes.map(([text, color]) => (
            <Typography key={text} variant="caption" sx={{ display: 'block', mt: 1, color }}>
              {text}
            </Typography>
          ))}
        </Grid>

        {/* Right: score-over-time timeline */}
        <Grid item xs={12} md={5}>
          <Box sx={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', mb: 0.5 }}>
            <Typography variant="caption" color="text.secondary">Exposure over time</Typography>
            <Box sx={{ display: 'flex', gap: 1 }}>
              {ftdPoints.length > 0 && (
                <Typography variant="caption" sx={{ color: FTD_COLOR, fontSize: 10, fontWeight: 600 }}>
                  ● follow-through day
                </Typography>
              )}
              {failedFtdPoints.length > 0 && (
                <Typography variant="caption" sx={{ color: FAILED_FTD_COLOR, fontSize: 10, fontWeight: 600 }}>
                  ○ failed FTD
                </Typography>
              )}
            </Box>
          </Box>
          <Box sx={{ height: 170 }}>
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={history} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
                <defs>
                  <linearGradient id="exposureFill" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%" stopColor={color} stopOpacity={0.4} />
                    <stop offset="100%" stopColor={color} stopOpacity={0.02} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" vertical={false} opacity={0.3} />
                <XAxis dataKey="label" tick={{ fontSize: 10 }} minTickGap={24} />
                <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tick={{ fontSize: 10 }} width={30} />
                <Tooltip content={<TimelineTooltip />} />
                <Area isAnimationActive={false} type="monotone" dataKey="exposure_score" stroke={color} strokeWidth={2} fill="url(#exposureFill)" />
                {ftdPoints.map((p) => (
                  <ReferenceDot
                    key={p.date}
                    x={p.label}
                    y={p.exposure_score}
                    r={4}
                    fill={palette.primary.main}
                    stroke={palette.background.paper}
                    strokeWidth={1.5}
                    ifOverflow="extendDomain"
                  />
                ))}
                {failedFtdPoints.map((p) => (
                  <ReferenceDot
                    key={`failed-${p.date}`}
                    x={p.label}
                    y={p.exposure_score}
                    r={4}
                    fill={palette.background.paper}
                    stroke={palette.error.main}
                    strokeWidth={2}
                    ifOverflow="extendDomain"
                  />
                ))}
              </AreaChart>
            </ResponsiveContainer>
          </Box>
        </Grid>

        {/* Far right: transparent "why" breakdown */}
        <Grid item xs={12} md={3}>
          <Typography variant="caption" color="text.secondary" sx={{ display: 'block', mb: 0.5 }}>
            Why this score
          </Typography>
          <Box sx={{ display: 'flex', flexDirection: 'column', gap: 0.25 }}>
            <Box sx={{ display: 'flex', justifyContent: 'space-between' }}>
              <Typography variant="caption" color="text.secondary">Base</Typography>
              <Typography variant="caption" sx={{ fontFamily: 'monospace' }}>{fmt(exposure?.components?.base ?? 0, 0)}</Typography>
            </Box>
            {contributions.map(([key, value]) => {
              const isCap = key.endsWith('_cap');
              return (
                <Box key={key} sx={{ display: 'flex', justifyContent: 'space-between', gap: 1 }}>
                  <Typography variant="caption" color="text.secondary" sx={{ overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {humanize(key.replace(/_cap$/, ''))}
                  </Typography>
                  <Typography
                    variant="caption"
                    sx={{ fontFamily: 'monospace', fontWeight: 600, color: isCap ? 'warning.main' : value < 0 ? 'error.main' : 'success.main' }}
                  >
                    {isCap ? `cap ${fmt(value, 0)}` : `${value > 0 ? '+' : ''}${fmt(value, 0)}`}
                  </Typography>
                </Box>
              );
            })}
          </Box>
        </Grid>
      </Grid>
    </Paper>
  );
}

export default memo(MarketHealthExposure);
