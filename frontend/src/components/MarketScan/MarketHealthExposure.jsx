import { Fragment, memo, useId, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { Box, Chip, Grid, Paper, Typography, useTheme } from '@mui/material';
import { monotoneXPath } from '../Scan/sparklineGeometry';

const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

// ISO 'YYYY-MM-DD' read as a calendar day, never through Date, so no timezone shifts it.
function isoParts(iso) {
  const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso || '');
  return m && MONTHS[m[2] - 1] ? { month: Number(m[2]), day: Number(m[3]) } : null;
}
const shortDate = (iso) => { const d = isoParts(iso); return d ? `${MONTHS[d.month - 1]} ${d.day}` : iso; };
const slashDate = (iso) => { const d = isoParts(iso); return d ? `${d.month}/${d.day}` : iso; };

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
  return `FTD ${slashDate(quality.ftd_date)}: ${parts.join(' · ')}`;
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

function TimelineTooltip({ point }) {
  const cycle = cycleLabel(point);
  return (
    <Paper elevation={3} sx={{ p: 1, whiteSpace: 'nowrap' }}>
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

// Semicircle gauge in a fixed 150x150 box: radius 75, ring from 72% to 100%.
const GAUGE_C = 75;
const GAUGE_R = 64.5;
const GAUGE_W = 21;

function gaugeArc(score) {
  const angle = Math.PI * (1 - score / 100);
  const x = GAUGE_C + GAUGE_R * Math.cos(angle);
  const y = GAUGE_C - GAUGE_R * Math.sin(angle);
  return `M${GAUGE_C - GAUGE_R},${GAUGE_C}A${GAUGE_R},${GAUGE_R},0,0,1,${x.toFixed(3)},${y.toFixed(3)}`;
}

function ExposureGauge({ score, color, track }) {
  const value = score == null || Number.isNaN(Number(score)) ? null : Math.min(100, Math.max(0, Number(score)));
  return (
    <svg
      width="100%"
      height="100%"
      viewBox="0 0 150 150"
      role="img"
      aria-label={value == null ? 'Exposure score unavailable' : `Exposure ${fmt(value, 0)} of 100`}
      style={{ display: 'block' }}
    >
      <path d={gaugeArc(100)} fill="none" stroke={track} strokeWidth={GAUGE_W} strokeLinecap="round" />
      {/* ponytail: a zero-length round-capped arc would paint a dot, so 0 draws no arc */}
      {value > 0 && (
        <path d={gaugeArc(value)} fill="none" stroke={color} strokeWidth={GAUGE_W} strokeLinecap="round" />
      )}
    </svg>
  );
}

const TIMELINE_HEIGHT = 170;
const DEFAULT_TIMELINE_WIDTH = 420;
const MARGIN = { top: 6, right: 8, bottom: 20, left: 30 };
const Y_TICKS = [0, 25, 50, 75, 100];

// Paints at a default width on frame 1, then tracks the container's real width.
function useContainerWidth(ref) {
  const [width, setWidth] = useState(DEFAULT_TIMELINE_WIDTH);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return undefined;
    if (el.clientWidth) setWidth(el.clientWidth);
    if (typeof ResizeObserver === 'undefined') return undefined;
    const observer = new ResizeObserver(([entry]) => {
      const next = Math.round(entry.contentRect.width);
      if (next) setWidth(next);
    });
    observer.observe(el);
    return () => observer.disconnect();
  }, [ref]);
  return width;
}

function ExposureTimeline({ history, color, palette }) {
  const containerRef = useRef(null);
  const width = useContainerWidth(containerRef);
  const gradientId = useId();
  const [activeIndex, setActiveIndex] = useState(null);

  const plotLeft = MARGIN.left;
  const plotRight = width - MARGIN.right;
  const plotBottom = TIMELINE_HEIGHT - MARGIN.bottom;
  const last = history.length - 1;
  const step = last > 0 ? (plotRight - plotLeft) / last : 0;
  const xAt = (i) => (last > 0 ? plotLeft + i * step : (plotLeft + plotRight) / 2);
  const yAt = (v) => plotBottom - (Math.min(100, Math.max(0, v)) / 100) * (plotBottom - MARGIN.top);
  const hasScore = (p) => p.exposure_score != null && !Number.isNaN(Number(p.exposure_score));

  // Null scores break the line into separate runs.
  const segments = [];
  let run = [];
  history.forEach((p, i) => {
    if (hasScore(p)) run.push([xAt(i), yAt(p.exposure_score)]);
    else if (run.length) { segments.push(run); run = []; }
  });
  if (run.length) segments.push(run);

  const tickCount = Math.min(history.length, Math.max(2, Math.floor((plotRight - plotLeft) / 80)));
  const xTicks = [...new Set(
    Array.from({ length: tickCount }, (_, k) => (tickCount > 1 ? Math.round((k * last) / (tickCount - 1)) : 0)),
  )];

  const handlePointer = (event) => {
    if (!history.length) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const scale = rect.width ? width / rect.width : 1;
    const x = (event.clientX - rect.left) * scale;
    setActiveIndex(step ? Math.min(last, Math.max(0, Math.round((x - plotLeft) / step))) : 0);
  };

  const active = activeIndex != null ? history[activeIndex] : null;
  const activeX = active ? xAt(activeIndex) : 0;
  const textStyle = { fontSize: 10, fill: palette.text.secondary };
  const markers = (flag) => history
    .map((p, i) => (p[flag] && hasScore(p) ? [xAt(i), yAt(p.exposure_score), p.date] : null))
    .filter(Boolean);

  return (
    <Box ref={containerRef} sx={{ position: 'relative', height: TIMELINE_HEIGHT }}>
      <svg
        width="100%"
        height={TIMELINE_HEIGHT}
        viewBox={`0 0 ${width} ${TIMELINE_HEIGHT}`}
        role="img"
        aria-label="Exposure score over time"
        style={{ display: 'block', touchAction: 'pan-y' }}
        onPointerDown={handlePointer}
        onPointerMove={handlePointer}
        onPointerLeave={() => setActiveIndex(null)}
      >
        <defs>
          <linearGradient id={gradientId} x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={color} stopOpacity={0.4} />
            <stop offset="100%" stopColor={color} stopOpacity={0.02} />
          </linearGradient>
        </defs>
        {Y_TICKS.map((tick) => (
          <g key={tick}>
            <line
              x1={plotLeft}
              x2={plotRight}
              y1={yAt(tick)}
              y2={yAt(tick)}
              stroke={palette.text.secondary}
              strokeOpacity={0.3}
              strokeDasharray="3 3"
            />
            <text x={plotLeft - 6} y={yAt(tick)} textAnchor="end" dominantBaseline="middle" style={textStyle}>
              {tick}
            </text>
          </g>
        ))}
        {xTicks.map((i) => (
          <text
            key={i}
            data-testid="timeline-x-tick"
            x={xAt(i)}
            y={TIMELINE_HEIGHT - 6}
            textAnchor={last > 0 && i === last ? 'end' : 'middle'}
            style={textStyle}
          >
            {shortDate(history[i].date)}
          </text>
        ))}
        {segments.map((run) => {
          const line = monotoneXPath(run);
          if (run.length === 1) return <circle key={run[0][0]} cx={run[0][0]} cy={run[0][1]} r={2.5} fill={color} />;
          const area = `${line}L${run[run.length - 1][0]},${plotBottom}L${run[0][0]},${plotBottom}Z`;
          return (
            <g key={run[0][0]}>
              <path d={area} fill={`url(#${gradientId})`} />
              <path d={line} fill="none" stroke={color} strokeWidth={2} />
            </g>
          );
        })}
        {markers('follow_through').map(([x, y, date]) => (
          <circle
            key={date}
            data-testid="ftd-marker"
            cx={x}
            cy={y}
            r={4}
            fill={palette.primary.main}
            stroke={palette.background.paper}
            strokeWidth={1.5}
          />
        ))}
        {markers('failed_ftd').map(([x, y, date]) => (
          <circle
            key={date}
            data-testid="failed-ftd-marker"
            cx={x}
            cy={y}
            r={4}
            fill={palette.background.paper}
            stroke={palette.error.main}
            strokeWidth={2}
          />
        ))}
        {active && (
          <g pointerEvents="none">
            <line x1={activeX} x2={activeX} y1={MARGIN.top} y2={plotBottom} stroke={palette.text.secondary} strokeOpacity={0.5} />
            {hasScore(active) && (
              <circle cx={activeX} cy={yAt(active.exposure_score)} r={4} fill={color} stroke={palette.background.paper} strokeWidth={1.5} />
            )}
          </g>
        )}
      </svg>
      {active && (
        <Box
          data-testid="timeline-tooltip"
          sx={{
            position: 'absolute',
            top: 0,
            left: `${(activeX / width) * 100}%`,
            // Flip to the left of the guide in the right half so it never clips.
            transform: activeX > width / 2 ? 'translateX(calc(-100% - 8px))' : 'translateX(8px)',
            pointerEvents: 'none',
            zIndex: 1,
          }}
        >
          <TimelineTooltip point={active} />
        </Box>
      )}
    </Box>
  );
}

function MarketHealthExposure({ exposure }) {
  const { palette } = useTheme();
  const color = stanceColor(exposure?.stance);

  const history = exposure?.history || [];

  // The "why": every score contribution except the starting base.
  const contributions = useMemo(
    () => Object.entries(exposure?.components || {}).filter(([key]) => key !== 'base'),
    [exposure?.components],
  );

  const hasFtd = history.some((p) => p.follow_through);
  const hasFailedFtd = history.some((p) => p.failed_ftd);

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
            <ExposureGauge score={score} color={color} track={palette.divider} />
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
              {hasFtd && (
                <Typography variant="caption" sx={{ color: FTD_COLOR, fontSize: 10, fontWeight: 600 }}>
                  ● follow-through day
                </Typography>
              )}
              {hasFailedFtd && (
                <Typography variant="caption" sx={{ color: FAILED_FTD_COLOR, fontSize: 10, fontWeight: 600 }}>
                  ○ failed FTD
                </Typography>
              )}
            </Box>
          </Box>
          <ExposureTimeline history={history} color={color} palette={palette} />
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
