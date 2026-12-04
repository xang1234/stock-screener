import { useMemo, memo } from 'react';
import { Box, Tooltip, useTheme } from '@mui/material';

import { barRects, roundedTopRectPath } from './sparklineGeometry';

/**
 * RS Sparkline Component
 *
 * Renders a column/bar sparkline showing the RS ratio trend
 * over the last 30 trading days. Mimics Google Sheets SPARKLINE formula:
 * =SPARKLINE(stock_price/SPY_price, {"charttype","column";"color","lightgreen";"highcolor","blue";"lowcolor","red"})
 *
 * Color coding (matching Google Sheets):
 * - Light green bars: All bars (default)
 * - Blue bar: Single highest RS ratio value (peak performance)
 * - Red bar: Single lowest RS ratio value (weakest point)
 */
function RSSparkline({ data, trend, width = 60, height = 20 }) {
  const { palette } = useTheme();
  const hasData = Array.isArray(data) && data.length > 0;
  // Raw RS ratios (stock_price / SPY_price), like Google Sheets
  // One compound path per colour (normal, max, min) instead of a path per bar:
  // tables render dozens of these, so 30 nodes per row adds up.
  const { normalPath, maxPath, minPath } = useMemo(() => {
    if (!hasData) {
      return { normalPath: '', maxPath: '', minPath: '' };
    }

    const values = data;
    let minVal = Infinity;
    let maxVal = -Infinity;
    let minIndex = -1;
    let maxIndex = -1;
    for (let i = 0; i < values.length; i += 1) {
      const value = values[i];
      if (typeof value !== 'number' || !Number.isFinite(value)) continue;
      if (value < minVal) {
        minVal = value;
        minIndex = i;
      }
      if (value > maxVal) {
        maxVal = value;
        maxIndex = i;
      }
    }
    if (maxIndex === -1) {
      return { normalPath: '', maxPath: '', minPath: '' };
    }

    const range = maxVal - minVal || 0.01;
    const padding = range * 0.1;

    const safeValues = values.map((value) => (
      typeof value === 'number' && Number.isFinite(value) ? value : minVal
    ));
    const bars = barRects(safeValues, {
      width,
      height,
      margin: 1,
      domain: [minVal - padding, maxVal + padding],
      maxBarSize: 3,
    });
    const normal = [];
    bars.forEach((rect, index) => {
      const value = values[index];
      if (typeof value !== 'number' || !Number.isFinite(value)) return;
      if (index !== maxIndex && index !== minIndex) normal.push(roundedTopRectPath(rect, 1));
    });
    return {
      normalPath: normal.join(' '),
      maxPath: roundedTopRectPath(bars[maxIndex], 1),
      minPath: minIndex !== maxIndex ? roundedTopRectPath(bars[minIndex], 1) : '',
    };
  }, [data, hasData, width, height]);

  // Get trend text and percentage for tooltip
  const tooltipText = useMemo(() => {
    if (!hasData) return 'No RS data';
    const trendText = trend === 1 ? 'Improving' : trend === -1 ? 'Declining' : 'Flat';
    const firstVal = data[0] || 1;
    const lastVal = data[data.length - 1] || 1;
    const change = ((lastVal - firstVal) / firstVal) * 100;
    const sign = change >= 0 ? '+' : '';
    return `RS ${trendText} (${sign}${change.toFixed(1)}% over 30d)`;
  }, [trend, data, hasData]);

  // No data - show placeholder
  if (!hasData) {
    return (
      <Box
        sx={{
          width,
          height,
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          color: 'text.disabled',
          fontSize: 10,
        }}
      >
        -
      </Box>
    );
  }

  return (
    <Tooltip
      title={tooltipText}
      arrow
      placement="top"
    >
      <Box sx={{ width, height, cursor: 'pointer' }}>
        <svg width={width} height={height} style={{ display: 'block' }}>
          {/* Google Sheets colours, in theme colours: accent for the highest
              value, red for the lowest, lighter green for the rest. */}
          {normalPath && <path d={normalPath} fill={palette.success.main} fillOpacity={0.55} />}
          {maxPath && <path d={maxPath} fill={palette.primary.main} fillOpacity={1} />}
          {minPath && <path d={minPath} fill={palette.error.main} fillOpacity={1} />}
        </svg>
      </Box>
    </Tooltip>
  );
}

// Memoize component - only re-render when data or dimensions change
export default memo(RSSparkline, (prevProps, nextProps) => {
  // Deep compare data arrays
  if (prevProps.data === nextProps.data) return true;
  if (!prevProps.data || !nextProps.data) return false;
  if (prevProps.data.length !== nextProps.data.length) return false;

  // For sparkline data, compare first, last, and length (sufficient for visual comparison)
  return (
    prevProps.data[0] === nextProps.data[0] &&
    prevProps.data[prevProps.data.length - 1] === nextProps.data[nextProps.data.length - 1] &&
    prevProps.trend === nextProps.trend &&
    prevProps.width === nextProps.width &&
    prevProps.height === nextProps.height
  );
});
