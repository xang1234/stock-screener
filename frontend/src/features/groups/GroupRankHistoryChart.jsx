import { useTheme } from '@mui/material';
import {
  LineChart,
  Line,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  ReferenceLine,
} from 'recharts';

// One year of group rank on a log scale, rank 1 on top. Its own module so the
// Group Rankings page can lazy-load it and keep recharts out of its chunk.
export default function GroupRankHistoryChart({ data }) {
  const { palette } = useTheme();
  return (
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 5, right: 20, left: 10, bottom: 25 }}>
        <CartesianGrid strokeDasharray="3 3" opacity={0.3} />
        <XAxis
          dataKey="displayDate"
          tick={{ fontSize: 11 }}
          interval={Math.floor(data.length / 6)}
          angle={-45}
          textAnchor="end"
          height={50}
        />
        <YAxis
          scale="log"
          domain={[1, 200]}
          reversed
          tick={{ fontSize: 10 }}
          tickFormatter={(value) => value}
          ticks={[1, 5, 10, 20, 50, 100, 197]}
        />
        <Tooltip
          contentStyle={{
            backgroundColor: 'rgba(0, 0, 0, 0.8)',
            border: 'none',
            borderRadius: 4,
            fontSize: 12,
          }}
          labelStyle={{ color: '#fff' }}
          itemStyle={{ color: '#fff' }}
          formatter={(value) => [`Rank: ${value}`, '']}
          labelFormatter={(label, payload) => payload?.[0]?.payload?.date || label}
        />
        <ReferenceLine y={20} stroke={palette.success.main} strokeDasharray="3 3" opacity={0.5} />
        <ReferenceLine y={177} stroke={palette.error.main} strokeDasharray="3 3" opacity={0.5} />
        <Line
          type="monotone"
          dataKey="rank"
          stroke={palette.primary.main}
          strokeWidth={2}
          dot={false}
          activeDot={{ r: 4 }}
        />
      </LineChart>
    </ResponsiveContainer>
  );
}
