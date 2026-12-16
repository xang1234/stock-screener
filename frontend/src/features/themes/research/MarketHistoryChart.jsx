import { Box, Stack, useTheme } from '@mui/material';
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { historyChart } from './marketHistoryModel';

function Swatch({ color, dash, vertical = false }) {
  const [x1, y1, x2, y2] = vertical ? [12, 0, 12, 12] : [0, 6, 24, 6];
  return (
    <Box component="svg" aria-hidden width={24} height={12} sx={{ flexShrink: 0 }}>
      <line x1={x1} y1={y1} x2={x2} y2={y2} stroke={color} strokeWidth={2} strokeDasharray={dash} />
    </Box>
  );
}

// Basket and benchmark indexes with rebalance markers. Its own module so the
// theme page can lazy-load it and keep recharts out of its chunk.
export default function MarketHistoryChart({ series, symbol }) {
  const { palette } = useTheme();
  const chart = historyChart(series);
  const legend = [
    [palette.primary.main, undefined, false, 'Theme basket (solid)'],
    [palette.text.secondary, '6 4', false, `${symbol} (dashed)`],
    [palette.warning.main, '2 3', true, 'R: rebalance'],
  ];
  return (
    <Stack spacing={1}>
      <Box role="img" aria-label={`Theme basket and ${symbol}, indexed to 100`} sx={{ height: 240 }}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={chart.rows} margin={{ top: 16, right: 12, bottom: 0, left: 0 }}>
            <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
            <XAxis dataKey="session_date" tick={{ fontSize: 11 }} tickFormatter={(date) => date.slice(5)} minTickGap={24} />
            <YAxis domain={['auto', 'auto']} width={40} tick={{ fontSize: 11 }} tickFormatter={(value) => value.toFixed(0)} />
            <Tooltip
              formatter={(value, name) => [value.toFixed(1), name]}
              contentStyle={{ backgroundColor: palette.background.paper, borderColor: palette.divider, fontSize: 12 }}
            />
            <ReferenceLine y={100} stroke={palette.divider} />
            {chart.rebalances.map((date) => (
              <ReferenceLine
                key={date}
                x={date}
                stroke={palette.warning.main}
                strokeDasharray="2 3"
                label={{ value: 'R', position: 'top', fill: palette.text.secondary, fontSize: 11 }}
              />
            ))}
            {chart.benchmarkLines.map((key) => (
              <Line
                key={key}
                className="history-benchmark"
                dataKey={key}
                name={symbol}
                stroke={palette.text.secondary}
                strokeDasharray="6 4"
                strokeWidth={1.5}
                dot={false}
                isAnimationActive={false}
              />
            ))}
            {chart.basketLines.map((key) => (
              <Line
                key={key}
                className="history-basket"
                dataKey={key}
                name="Theme basket"
                stroke={palette.primary.main}
                strokeWidth={2}
                dot={false}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        </ResponsiveContainer>
      </Box>
      <Stack direction="row" spacing={2} useFlexGap flexWrap="wrap" sx={{ typography: 'caption', color: 'text.secondary' }}>
        {legend.map(([color, dash, vertical, label]) => (
          <Stack key={label} direction="row" spacing={0.5} alignItems="center">
            <Swatch color={color} dash={dash} vertical={vertical} />
            <span>{label}</span>
          </Stack>
        ))}
      </Stack>
    </Stack>
  );
}
