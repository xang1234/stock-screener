import { useMemo } from 'react';
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Box, Paper, Stack, Typography, useTheme } from '@mui/material';
import { format, parseISO } from 'date-fns';

// Against primary.main on each mode's paper, these pass the dataviz palette checks (CVD, contrast).
const EXPECTED_COLOR = { light: '#d9480f', dark: '#e07b39' };

// Steps that divide 1, so the $1 start is always a labelled tick.
const STEPS = [0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1];

const dollars = (value) => `$${value.toFixed(2)}`;

function dollarTicks(rows) {
  const values = rows.flatMap((row) => [row.picks, row.expected, row.market]);
  const low = Math.min(1, ...values);
  const high = Math.max(1, ...values);
  const step = STEPS.find((candidate) => (high - low) / candidate <= 5) ?? 1;
  const first = Math.floor(low / step);
  return Array.from({ length: Math.ceil(high / step) - first + 1 }, (_, index) => Number(((first + index) * step).toFixed(2)));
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
          <Typography variant="caption">{`${line.name} ${dollars(row[line.key])}`}</Typography>
        </Stack>
      ))}
    </Paper>
  );
}

export default function FactorGrowthChart({ growth, expected }) {
  const { palette } = useTheme();
  const { rows, months, ticks } = useMemo(() => {
    const points = growth.dates.map((date, index) => ({
      date, picks: growth.picks[index], expected: expected[index], market: growth.market[index],
    }));
    return {
      rows: points,
      // One x tick per month, on its first fit day.
      months: points.filter((row, index) => index === 0 || row.date.slice(0, 7) !== points[index - 1].date.slice(0, 7)).map((row) => row.date),
      ticks: dollarTicks(points),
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
      <Typography component="h3" variant="subtitle2" sx={{ fontWeight: 700 }}>Growth of $1</Typography>
      <Box
        role="img"
        aria-label={`Growth of $1 from ${rows[0].date} to ${last.date}: `
          + `${series.map((line) => `${line.name.toLowerCase()} ${dollars(last[line.key])}`).join(', ')}.`}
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
              domain={[ticks[0], ticks[ticks.length - 1]]}
              ticks={ticks}
              tickFormatter={dollars}
              width={44}
              tick={tick}
              axisLine={false}
              tickLine={false}
            />
            <ReferenceLine y={1} stroke={palette.text.disabled} />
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
            <Typography variant="caption">{`${line.name} ${dollars(last[line.key])}`}</Typography>
          </Stack>
        ))}
      </Stack>
      <Typography variant="caption" color="text.secondary">
        The gap between picks and expected is the alpha, plus noise.
      </Typography>
    </Stack>
  );
}
