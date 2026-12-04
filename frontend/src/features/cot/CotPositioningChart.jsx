import { useMemo, useRef, useState } from 'react';
import { Box, Button, Stack, Typography } from '@mui/material';

import useContainerWidth from '../../hooks/useContainerWidth';
import {
  buildCotChartRows,
  cotRangeLabel,
  formatCotNumber,
  formatCotPercent,
  priceStateLabel,
} from './cotPresentation';

const COLORS = ['#4f7cac', '#d96c75', '#d9a441', '#6da77f', '#8e7cc3'];
const LONG_SHORT_SERIES = [
  { key: 'long', label: 'Long', color: '#4f7cac' },
  { key: 'short', label: 'Short', color: '#d96c75' },
];
const PRICE_COLOR = '#8796a5';
const OI_COLOR = '#6da77f';

const DEFAULT_WIDTH = 640;
const CHART_HEIGHT = 370;
const LEGEND_HEIGHT = 28;
const PLOT_HEIGHT = CHART_HEIGHT - LEGEND_HEIGHT;
const OI_HEIGHT = 120;
const MARGIN = { top: 10, right: 60, bottom: 24, left: 68 };
const OI_MARGIN = { top: 6, bottom: 6 };
const MAX_BAR = 24;
const X_TICK_SPACING = 90;

const round = (n) => Number(n.toPrecision(12));
const px = (n) => Number(n.toFixed(2));

// 1-2-2.5-5 steps that cover [min, max] and always land on zero when the range spans it.
function niceTicks(min, max, count = 5) {
  if (min === max) {
    const pad = Math.abs(min) || 1;
    return niceTicks(min - pad, max + pad, count);
  }
  const raw = (max - min) / count;
  const mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= raw);
  const first = Math.floor(min / step);
  return Array.from({ length: Math.ceil(max / step) - first + 1 }, (_, k) => round((first + k) * step));
}

const linear = ([d0, d1], [r0, r1]) => (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);

// stackOffset="sign": positives stack up from zero, negatives stack down from zero.
function stackBySign(rows, series) {
  const up = rows.map(() => 0);
  const down = rows.map(() => 0);
  const stacked = series.map((item) => ({
    ...item,
    spans: rows.map((row, i) => {
      const value = row[item.key];
      if (!value) return null;
      const totals = value > 0 ? up : down;
      const base = totals[i];
      totals[i] += value;
      return [base, totals[i]];
    }),
  }));
  return { stacked, min: Math.min(0, ...down), max: Math.max(0, ...up) };
}

// One path per series keeps a 260-week, 5-participant chart at a handful of DOM nodes.
const barsPath = (spans, xAt, barWidth, y) => spans.map((span, i) => {
  if (!span) return '';
  const top = Math.min(y(span[0]), y(span[1]));
  const height = Math.abs(y(span[0]) - y(span[1]));
  return `M${px(xAt(i))},${px(top)}h${px(barWidth)}v${px(height)}h${px(-barWidth)}Z`;
}).join('');

// Null prices break the line (connectNulls={false}).
function priceLinePath(rows, xCenter, y) {
  let d = '';
  let pen = 'M';
  rows.forEach((row, i) => {
    if (row.price === null || row.price === undefined) {
      pen = 'M';
      return;
    }
    d += `${pen}${px(xCenter(i))},${px(y(row.price))}`;
    pen = 'L';
  });
  return d;
}

const CotTooltip = ({ row, history, mode, participant, visibleParticipants }) => {
  const positions = Object.values(row.positions).filter((position) => (
    mode === 'net'
      ? visibleParticipants.includes(position.participant)
      : position.participant === participant
  ));
  return (
    <Box sx={{ bgcolor: 'background.paper', border: 1, borderColor: 'divider', p: 1, width: 300, color: 'text.primary' }}>
      <Typography variant="subtitle2">{row.reportDate}</Typography>
      {positions.map((position) => (
        <Typography variant="caption" display="block" key={position.participant}>
          {position.label}: Long {formatCotNumber(position.long)} · Short {formatCotNumber(position.short)} · Net {formatCotNumber(position.net)} · 3Y {position.percentile_status === 'available' ? formatCotPercent(position.percentile_3y, 0) : 'building'}
        </Typography>
      ))}
      <Typography variant="caption" display="block">Open interest: {formatCotNumber(row.openInterest)}</Typography>
      <Typography variant="caption" display="block">
        Price: {row.price === null ? '—' : `${formatCotNumber(row.price)} (${row.priceDate})`} · {priceStateLabel(history.price_mapping_kind, history.price_coverage_state)}
      </Typography>
    </Box>
  );
};

const LegendItem = ({ color, label, dashed = false }) => (
  <Stack direction="row" spacing={0.5} alignItems="center" component="span">
    <svg width={dashed ? 18 : 10} height={10} aria-hidden="true">
      {dashed
        ? <line x1={0} x2={18} y1={5} y2={5} stroke={color} strokeWidth={2} strokeDasharray="5 4" />
        : <rect width={10} height={10} fill={color} />}
    </svg>
    <Typography variant="caption">{label}</Typography>
  </Stack>
);

const axisText = { fontSize: 10, fill: 'currentColor' };

const CotPositioningChart = ({ history, mode, participant, visibleParticipants, onToggleParticipant }) => {
  const containerRef = useRef(null);
  const width = useContainerWidth(containerRef, DEFAULT_WIDTH);
  const [hover, setHover] = useState(null);

  const participants = history.weeks[0]?.positions || [];
  const visible = visibleParticipants || participants.map((item) => item.participant);
  const description = `${history.display_name} ${mode === 'net' ? 'net positioning' : 'long and short positioning'} for ${mode === 'net' ? `${participants.length} CFTC participant groups` : participants.find((item) => item.participant === participant)?.label || 'the selected CFTC participant'} over ${cotRangeLabel(history.range)} report weeks; dashed line is ${priceStateLabel(history.price_mapping_kind, history.price_coverage_state).toLowerCase()} price context.`;
  const descriptionId = `cot-chart-description-${history.slug}`;
  // A string key so a fresh-but-equal visible array does not rebuild the geometry.
  const visibleKey = visible.join('|');

  const chart = useMemo(() => {
    const rows = buildCotChartRows(history, { mode, participant });
    const shown = visibleKey.split('|');
    const series = mode === 'net'
      ? (history.weeks[0]?.positions || [])
        .map((item, index) => ({ key: item.participant, label: item.label, color: COLORS[index % COLORS.length] }))
        .filter((item) => shown.includes(item.key))
      : LONG_SHORT_SERIES;

    const plotLeft = MARGIN.left;
    const plotRight = Math.max(plotLeft + 1, width - MARGIN.right);
    const band = (plotRight - plotLeft) / Math.max(1, rows.length);
    const barWidth = Math.min(MAX_BAR, band * 0.88);
    const xAt = (i) => plotLeft + i * band + (band - barWidth) / 2;
    const xCenter = (i) => plotLeft + (i + 0.5) * band;

    const { stacked, min, max } = stackBySign(rows, series);
    const positionTicks = niceTicks(min, max);
    const yPosition = linear([positionTicks[0], positionTicks.at(-1)], [PLOT_HEIGHT - MARGIN.bottom, MARGIN.top]);

    const prices = rows.map((row) => row.price).filter((value) => value !== null && value !== undefined);
    const priceTicks = prices.length ? niceTicks(Math.min(...prices), Math.max(...prices)) : [];
    const yPrice = prices.length
      ? linear([priceTicks[0], priceTicks.at(-1)], [PLOT_HEIGHT - MARGIN.bottom, MARGIN.top])
      : null;

    const openInterest = rows.map((row) => (row.openInterest ? [0, row.openInterest] : null));
    const oiTicks = niceTicks(0, Math.max(0, ...rows.map((row) => row.openInterest || 0)), 3);
    const yOi = linear([0, oiTicks.at(-1)], [OI_HEIGHT - OI_MARGIN.bottom, OI_MARGIN.top]);

    const tickCount = Math.min(rows.length, Math.max(2, Math.floor((plotRight - plotLeft) / X_TICK_SPACING)));
    const xTicks = [...new Set(Array.from({ length: tickCount }, (_, k) => (
      tickCount > 1 ? Math.round((k * (rows.length - 1)) / (tickCount - 1)) : 0
    )))];

    return {
      rows,
      series: stacked.map((item) => ({ ...item, d: barsPath(item.spans, xAt, barWidth, yPosition) })),
      plotLeft,
      plotRight,
      band,
      xCenter,
      xTicks,
      positionTicks,
      yPosition,
      priceTicks,
      yPrice,
      pricePath: yPrice ? priceLinePath(rows, xCenter, yPrice) : '',
      oiTicks,
      yOi,
      oiPath: barsPath(openInterest, xAt, barWidth, yOi),
    };
  }, [history, mode, participant, visibleKey, width]);

  const { rows, plotLeft, plotRight, band, xCenter } = chart;
  const plotBottom = PLOT_HEIGHT - MARGIN.bottom;

  const handlePointer = (target) => (event) => {
    if (!rows.length) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const x = (event.clientX - rect.left) * (rect.width ? width / rect.width : 1);
    const index = Math.min(rows.length - 1, Math.max(0, Math.floor((x - plotLeft) / band)));
    setHover((current) => (current?.index === index && current.target === target ? current : { index, target }));
  };
  const pointerProps = (target) => ({
    onPointerDown: handlePointer(target),
    onPointerMove: handlePointer(target),
    onPointerLeave: () => setHover(null),
    style: { display: 'block', touchAction: 'pan-y' },
  });

  const activeRow = hover ? rows[hover.index] : null;
  const activeX = activeRow ? xCenter(hover.index) : 0;
  const tooltipSx = {
    position: 'absolute',
    top: 0,
    left: `${(activeX / width) * 100}%`,
    // Flip to the left of the guide in the right half so it never clips.
    transform: activeX > width / 2 ? 'translateX(calc(-100% - 8px))' : 'translateX(8px)',
    pointerEvents: 'none',
    zIndex: 1,
  };
  const highlight = (bottom, top) => activeRow && (
    <rect
      x={px(plotLeft + hover.index * band)}
      y={top}
      width={px(band)}
      height={bottom - top}
      fill="currentColor"
      opacity={0.12}
      pointerEvents="none"
    />
  );

  return (
    <Box ref={containerRef}>
      {mode === 'net' && (
        <Stack direction="row" spacing={0.5} useFlexGap flexWrap="wrap" sx={{ mb: 1 }} aria-label="COT participant legend">
          {participants.map((item, index) => (
            <Button
              key={item.participant}
              size="small"
              variant={visible.includes(item.participant) ? 'contained' : 'outlined'}
              aria-pressed={visible.includes(item.participant)}
              onClick={() => onToggleParticipant?.(item.participant)}
              sx={{ color: visible.includes(item.participant) ? undefined : COLORS[index % COLORS.length] }}
            >
              {item.label}
            </Button>
          ))}
        </Stack>
      )}
      <Box
        role="img"
        aria-label={description}
        aria-describedby={descriptionId}
        sx={{ position: 'relative', width: '100%', height: CHART_HEIGHT, color: 'text.secondary' }}
      >
        <svg
          data-testid="cot-positioning-svg"
          width="100%"
          height={PLOT_HEIGHT}
          viewBox={`0 0 ${width} ${PLOT_HEIGHT}`}
          {...pointerProps('main')}
        >
          {chart.positionTicks.map((tick) => (
            <g key={tick}>
              <line x1={plotLeft} x2={plotRight} y1={px(chart.yPosition(tick))} y2={px(chart.yPosition(tick))} stroke="currentColor" strokeDasharray="3 3" opacity={0.25} />
              <text x={plotLeft - 6} y={chart.yPosition(tick)} textAnchor="end" dominantBaseline="middle" style={axisText}>
                {formatCotNumber(tick)}
              </text>
            </g>
          ))}
          {chart.priceTicks.map((tick) => (
            <text key={tick} x={plotRight + 6} y={chart.yPrice(tick)} dominantBaseline="middle" style={axisText}>
              {formatCotNumber(tick)}
            </text>
          ))}
          {chart.xTicks.map((i) => (
            <text
              key={i}
              data-testid="cot-x-tick"
              x={xCenter(i)}
              y={PLOT_HEIGHT - 6}
              textAnchor={i === 0 && rows.length > 1 ? 'start' : i === rows.length - 1 && i > 0 ? 'end' : 'middle'}
              style={axisText}
            >
              {rows[i].reportDate}
            </text>
          ))}
          {highlight(plotBottom, MARGIN.top)}
          {chart.series.map((item) => (
            <path key={item.key} data-testid="cot-series" data-series={item.key} d={item.d} fill={item.color} />
          ))}
          <line
            x1={plotLeft}
            x2={plotRight}
            y1={px(chart.yPosition(0))}
            y2={px(chart.yPosition(0))}
            stroke="currentColor"
            opacity={0.45}
          />
          {chart.pricePath && (
            <path data-testid="cot-price-line" d={chart.pricePath} stroke={PRICE_COLOR} strokeDasharray="5 4" strokeWidth={1.5} fill="none" />
          )}
        </svg>
        <Stack direction="row" spacing={1.5} useFlexGap flexWrap="wrap" justifyContent="center" sx={{ height: LEGEND_HEIGHT, alignItems: 'center' }}>
          {chart.series.map((item) => <LegendItem key={item.key} color={item.color} label={item.label} />)}
          {chart.pricePath && <LegendItem color={PRICE_COLOR} label="Price" dashed />}
        </Stack>
        {activeRow && hover.target === 'main' && (
          <Box data-testid="cot-tooltip" sx={tooltipSx}>
            <CotTooltip
              row={activeRow}
              history={history}
              mode={mode}
              participant={participant}
              visibleParticipants={visible}
            />
          </Box>
        )}
      </Box>
      <Typography id={descriptionId} variant="caption" color="text.secondary">{description}</Typography>
      <Typography variant="overline" display="block" sx={{ mt: 1 }}>Open Interest</Typography>
      <Box sx={{ position: 'relative', width: '100%', height: OI_HEIGHT, color: 'text.secondary' }}>
        <svg data-testid="cot-oi-svg" width="100%" height={OI_HEIGHT} viewBox={`0 0 ${width} ${OI_HEIGHT}`} {...pointerProps('oi')}>
          {chart.oiTicks.map((tick) => (
            <text key={tick} x={plotLeft - 6} y={chart.yOi(tick)} textAnchor="end" dominantBaseline="middle" style={axisText}>
              {formatCotNumber(tick)}
            </text>
          ))}
          {highlight(OI_HEIGHT - OI_MARGIN.bottom, OI_MARGIN.top)}
          <path data-testid="cot-oi-bars" d={chart.oiPath} fill={OI_COLOR} />
        </svg>
        {activeRow && hover.target === 'oi' && (
          <Box data-testid="cot-oi-tooltip" sx={tooltipSx}>
            <Box sx={{ bgcolor: 'background.paper', border: 1, borderColor: 'divider', p: 1, color: 'text.primary', whiteSpace: 'nowrap' }}>
              <Typography variant="subtitle2">{activeRow.reportDate}</Typography>
              <Typography variant="caption" display="block">Open interest: {formatCotNumber(activeRow.openInterest)}</Typography>
            </Box>
          </Box>
        )}
      </Box>
    </Box>
  );
};

export default CotPositioningChart;
