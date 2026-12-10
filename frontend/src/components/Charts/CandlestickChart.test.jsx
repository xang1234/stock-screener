import { describe, it, expect, vi, beforeEach } from 'vitest';
import { Profiler } from 'react';
import { act, screen } from '@testing-library/react';
import { ThemeProvider, createTheme } from '@mui/material';
import { renderWithProviders } from '../../test/renderWithProviders';
import { getDesignTokens } from '../../theme';
import CandlestickChart from './CandlestickChart';

// One entry per chart the component creates: the live set of visible-range
// handlers on its time scale, its visible logical range, and the series it
// drew. A removed chart throws if touched, like the real one.
const charts = vi.hoisted(() => []);

vi.mock('./createPriceChartSeries', () => ({
  createPriceChartSeries: () => {
    const handlers = new Set();
    let removed = false;
    const live = (fn) => (...args) => {
      if (removed) throw new Error('chart disposed');
      return fn(...args);
    };
    const series = () => {
      const s = { data: null, margins: null };
      s.setData = (data) => { s.data = data; };
      s.priceScale = () => ({ applyOptions: (o) => { s.margins = o.scaleMargins; } });
      return s;
    };
    const record = {
      handlers,
      range: null,
      candles: series(),
      volume: series(),
      rs: series(),
      markers: null,
    };
    // Returns void, like lightweight-charts 5.x (no unsubscribe function).
    const timeScale = {
      subscribeVisibleTimeRangeChange: live((h) => { handlers.add(h); }),
      unsubscribeVisibleTimeRangeChange: live((h) => { handlers.delete(h); }),
      fitContent: live(() => { record.range = 'fit'; }),
      setVisibleRange: () => {},
      getVisibleRange: () => null,
      getVisibleLogicalRange: live(() => record.range),
      setVisibleLogicalRange: live((range) => { record.range = range; }),
    };
    const chart = {
      timeScale: () => timeScale,
      subscribeCrosshairMove: (h) => { record.crosshair = h; },
      applyOptions: () => {},
      resize: () => {},
      remove: () => { removed = true; },
    };
    charts.push(record);
    return {
      chart,
      volumeSeries: record.volume,
      candlestickSeries: record.candles,
      ema10Series: series(),
      ema20Series: series(),
      ema50Series: series(),
      rsLineSeries: record.rs,
      rsMarkers: { setMarkers: (m) => { record.markers = m; } },
    };
  },
}));

const onRange = () => {};
const chart = (props) => (
  <CandlestickChart priceData={[]} onVisibleRangeChange={onRange} height={400} {...props} />
);

describe('CandlestickChart visible-range subscription', () => {
  beforeEach(() => {
    charts.length = 0;
  });

  it('keeps a single range handler while stepping through symbols', () => {
    const { rerender } = renderWithProviders(chart({ symbol: 'AAA' }));
    rerender(chart({ symbol: 'BBB' }));
    rerender(chart({ symbol: 'CCC' }));

    expect(charts).toHaveLength(1);
    expect(charts[0].handlers.size).toBe(1);
  });

  it('unsubscribes when the range callback is cleared', () => {
    const { rerender } = renderWithProviders(chart({ symbol: 'AAA' }));
    rerender(chart({ symbol: 'AAA', onVisibleRangeChange: null }));

    expect(charts[0].handlers.size).toBe(0);
  });

  it('subscribes the rebuilt chart when a visual input recreates it', () => {
    const { rerender, unmount } = renderWithProviders(chart({ symbol: 'AAA' }));
    rerender(chart({ symbol: 'AAA', height: 500 }));

    expect(charts).toHaveLength(2);
    expect(charts[1].handlers.size).toBe(1);
    unmount();
  });
});

describe('CandlestickChart rebuild on a theme toggle', () => {
  const bars = ['2026-01-05', '2026-01-06', '2026-01-07'].map((date, i) => ({
    date, open: 10 + i, high: 11 + i, low: 9 + i, close: 10.5 + i, volume: 1000,
  }));
  const rsLine = bars.map((b, i) => ({ time: b.date, value: 1 + i / 10 }));
  // Held stable so only the theme changes between renders; a fresh array would
  // re-run the RS effects through rsData and hide a missing chartBuild dep.
  const blueDots = ['2026-01-07'];
  const inTheme = (mode, priceData = bars) => (
    <ThemeProvider theme={createTheme(getDesignTokens(mode))}>
      {chart({ symbol: 'AAA', priceData, rsLineData: rsLine, blueDots })}
    </ThemeProvider>
  );

  beforeEach(() => {
    charts.length = 0;
  });

  it('draws the data, RS line and RS band on the rebuilt chart', () => {
    const { rerender } = renderWithProviders(inTheme('dark'));
    rerender(inTheme('light'));

    expect(charts).toHaveLength(2);
    const rebuilt = charts[1];
    expect(rebuilt.candles.data.map((c) => c.time)).toEqual(bars.map((b) => b.date));
    expect(rebuilt.volume.data).toHaveLength(bars.length);
    expect(rebuilt.rs.data).toEqual(rsLine);
    expect(rebuilt.markers).toEqual([expect.objectContaining({ time: '2026-01-07' })]);
    expect(rebuilt.rs.margins).toEqual(expect.objectContaining({ bottom: 0.22 }));
  });

  it('keeps the visible range instead of re-fitting', () => {
    const { rerender } = renderWithProviders(inTheme('dark'));
    charts[0].range = { from: 1, to: 2 }; // the user zoomed in
    rerender(inTheme('light'));

    expect(charts[1].range).toEqual({ from: 1, to: 2 });
  });

  it('drops the kept range when the rebuilt chart has no candles', () => {
    const { rerender } = renderWithProviders(inTheme('dark'));
    charts[0].range = { from: 1, to: 2 };
    rerender(inTheme('light', []));
    rerender(inTheme('light'));

    expect(charts[1].range).not.toEqual({ from: 1, to: 2 });
  });
});

describe('CandlestickChart OHLC legend', () => {
  const bars = [
    { date: '2026-01-05', open: 10, high: 12, low: 9, close: 11, volume: 1000 },
    { date: '2026-01-06', open: 11, high: 14, low: 10, close: 13.2, volume: 1000 },
  ];

  beforeEach(() => {
    charts.length = 0;
  });

  it('re-renders on hover only when the crosshair reaches another bar', () => {
    let commits = 0;
    renderWithProviders(
      <Profiler id="chart" onRender={() => { commits += 1; }}>
        {chart({ symbol: 'AAA', priceData: bars })}
      </Profiler>,
    );
    const { crosshair, candles } = charts[0];
    const hover = (bar) => act(() => crosshair({
      time: bar.date,
      seriesData: new Map([[candles, { ...bar, time: bar.date }]]),
    }));
    // Latest bar is the default legend: C 13.20, +20.00% on the 11.00 close.
    expect(screen.getByText('13.20')).toBeInTheDocument();
    expect(screen.getByText('+20.00%')).toBeInTheDocument();

    hover(bars[0]);
    expect(screen.getByText('11.00')).toBeInTheDocument();
    const afterFirstHover = commits;

    hover(bars[0]);
    hover(bars[0]);
    expect(commits).toBe(afterFirstHover);

    hover(bars[1]);
    expect(commits).toBe(afterFirstHover + 1);
    expect(screen.getByText('13.20')).toBeInTheDocument();
  });
});
