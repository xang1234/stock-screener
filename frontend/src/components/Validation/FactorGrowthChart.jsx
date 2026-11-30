import { useMemo } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Box, Paper, Stack, Typography, useTheme } from '@mui/material';
import { format, parseISO } from 'date-fns';

// Against primary.main on each mode's paper, these pass the dataviz palette checks (CVD, contrast).
const EXPECTED_COLOR = { light: '#d9480f', dark: '#e07b39' };

// Growth of 100 reads the same in yen, dollars or Hong Kong dollars: 110 is a 10% gain.
const START = 100;
// The API's growth of 1.0 has 4 decimals, so this is exact to 2 and 1.15 ticks as 115, not 114.99999.
const fromOne = (value) => Math.round(value * 10_000) / 100;
const MAX_TICKS = 6;
const STEPS = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000, 2000, 2500, 5000];
const whole = (value) => String(Math.round(value));

function growthTicks(rows) {
  const values = rows.flatMap((row) => [row.picks, row.expected, row.market]);
  const low = Math.min(START, ...values);
  const high = Math.max(START, ...values);
  const count = (step) => Math.ceil(high / step) - Math.floor(low / step) + 1;
  const fits = (candidate) => count(candidate) <= MAX_TICKS;
  // Past the listed steps the 1/2/5 progression goes on, so any finite range fits in six ticks.
  let step = STEPS.find(fits);
  for (let scale = 10_000; step === undefined; scale *= 10) step = [scale, 2 * scale, 5 * scale].find(fits);
  const first = Math.floor(low / step);
  const multiples = Array.from({ length: count(step) }, (_, index) => (first + index) * step);
  // The start is always labelled. A step that skips it, such as 250, gives up the multiples within
  // a step of it, so no two labels sit closer than a step.
  const ticks = multiples.filter((tick) => Math.abs(tick - START) >= step).concat(START).sort((a, b) => a - b);
  return { ticks, domain: [Math.min(low, ticks[0]), ticks[ticks.length - 1]] };
}

function Swatch({ color, dashed }) {
  return <Box component="span" sx={{ width: 16, borderTop: `2px ${dashed ? 'dashed' : 'solid'} ${color}`, flexShrink: 0 }} />;
}

function GrowthTooltip({ active, payload, label, series }) {
  if (!active || !payload?.length) return null;
  const row = payload[0].payload;
  return (
    <Paper variant="outlined" sx={{ px: 1, py: 0.75 }}>
      <Typography variant="caption" sx={{ display: 'block', fontWeight: 600 }}>{format(parseISO(label), 'd MMM yyyy')}</Typography>
      {series.map((line) => (
        <Stack key={line.key} direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
          <Swatch color={line.color} dashed={line.dashed} />
          <Typography variant="caption">{`${line.name} ${whole(row[line.key])}`}</Typography>
        </Stack>
      ))}
    </Paper>
  );
}

export default function FactorGrowthChart({ growth, expected }) {
  const { palette } = useTheme();
  const { rows, months, axis } = useMemo(() => {
    const points = growth.dates.map((date, index) => ({
      date, picks: fromOne(growth.picks[index]), expected: fromOne(expected[index]), market: fromOne(growth.market[index]),
    }));
    return {
      rows: points,
      // One x tick per month, on its first fit day.
      months: points.filter((row, index) => index === 0 || row.date.slice(0, 7) !== points[index - 1].date.slice(0, 7)).map((row) => row.date),
      axis: growthTicks(points),
    };
  }, [growth, expected]);
  const series = [
    { key: 'picks', name: 'Picks', color: palette.primary.main },
    { key: 'expected', name: 'Expected from exposures', color: EXPECTED_COLOR[palette.mode], dashed: true },
    { key: 'market', name: 'Market', color: palette.text.secondary },
  ];
  const last = rows[rows.length - 1];
  const tick = { fill: palette.text.secondary, fontSize: 11 };
  return (
    <Stack spacing={0.75}>
      <Typography component="h3" variant="subtitle2" sx={{ fontWeight: 700 }}>{`Growth of ${START}`}</Typography>
      <Box
        role="img"
        aria-label={`Growth of ${START} from ${rows[0].date} to ${last.date}: `
          + `${series.map((line) => `${line.name.toLowerCase()} ${whole(last[line.key])}`).join(', ')}.`}
        sx={{ height: { xs: 180, sm: 220 } }}
      >
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 8, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke={palette.divider} />
            <XAxis
              dataKey="date"
              ticks={months}
              tickFormatter={(date) => format(parseISO(date), "MMM ''yy")}
              minTickGap={32}
              tick={tick}
              axisLine={false}
              tickLine={false}
            />
            <YAxis
              domain={axis.domain}
              ticks={axis.ticks}
              // Every tick, 100 included: the spacing above already keeps labels apart.
              interval={0}
              tickFormatter={whole}
              // About 7px a digit at 11px, plus the gap to the plot.
              width={8 + 7 * Math.max(...axis.ticks.map((value) => whole(value).length))}
              tick={tick}
              axisLine={false}
              tickLine={false}
            />
            <ReferenceLine y={START} stroke={palette.text.disabled} />
            <Tooltip content={<GrowthTooltip series={series} />} cursor={{ stroke: palette.text.disabled }} />
            {/* Drawn bottom to top, so the picks sit over the lines they are compared with. */}
            {[...series].reverse().map((line) => (
              <Line
                key={line.key}
                dataKey={line.key}
                name={line.name}
                stroke={line.color}
                strokeWidth={2}
                strokeDasharray={line.dashed ? '5 4' : undefined}
                dot={false}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </Box>
      <Stack direction="row" sx={{ flexWrap: 'wrap', columnGap: 2, rowGap: 0.5 }}>
        {series.map((line) => (
          <Stack key={line.key} direction="row" spacing={0.75} sx={{ alignItems: 'center' }}>
            <Swatch color={line.color} dashed={line.dashed} />
            <Typography variant="caption">{`${line.name} ${whole(last[line.key])}`}</Typography>
          </Stack>
        ))}
      </Stack>
      <Typography variant="caption" color="text.secondary">
        The gap between picks and expected is roughly the alpha. Day-to-day noise also drags the picks line down a little as it compounds.
      </Typography>
    </Stack>
  );
}
