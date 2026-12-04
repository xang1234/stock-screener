import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import CotPositioningChart from './CotPositioningChart';
import CotPositioningView from './CotPositioningView';
import { cotCatalogFixture, makeCotHistory } from './__fixtures__/cotResponses';

// Each bar is drawn as "Mx,y h<w> v<h> h-<w> Z" inside one path per series.
const bars = (path) => [...path.getAttribute('d').matchAll(/M([\d.-]+),([\d.-]+)h([\d.-]+)v([\d.-]+)/g)]
  .map(([, x, top, , height]) => ({ x: Number(x), top: Number(top), bottom: Number(top) + Number(height) }));
const series = () => screen.getAllByTestId('cot-series');
const seriesPath = (key) => series().find((path) => path.dataset.series === key);

const renderChart = (history, props = {}) => render(
  <CotPositioningChart history={history} mode="net" participant="leveraged_funds" {...props} />,
);

describe('CotPositioningChart', () => {
  it('stacks net positions by sign from a shared zero line', () => {
    const history = makeCotHistory({ weekCount: 3 });
    history.weeks.forEach((week) => {
      week.positions[0].net = 100; // dealer
      week.positions[1].net = -50; // asset manager
      week.positions[2].net = 30; // leveraged funds
    });
    renderChart(history);

    const [dealer] = bars(seriesPath('dealer_intermediary'));
    const [asset] = bars(seriesPath('asset_manager'));
    const [leveraged] = bars(seriesPath('leveraged_funds'));
    expect(asset.top).toBeCloseTo(dealer.bottom, 1);
    expect(leveraged.bottom).toBeCloseTo(dealer.top, 1);
    expect(asset.bottom).toBeGreaterThan(asset.top);
  });

  it('toggles participants and switches to diverging Long & Short bars', () => {
    render(
      <CotPositioningView
        catalog={cotCatalogFixture}
        history={makeCotHistory()}
        selectedSlug="sp-500"
        range="1y"
      />,
    );
    expect(series()).toHaveLength(5);

    const dealerButton = screen.getByRole('button', { name: 'Dealer/Intermediary' });
    fireEvent.click(dealerButton);
    expect(dealerButton).toHaveAttribute('aria-pressed', 'false');
    expect(series().map((path) => path.dataset.series)).not.toContain('dealer_intermediary');
    expect(series()).toHaveLength(4);

    fireEvent.click(screen.getByRole('button', { name: 'Long & Short' }));
    expect(screen.getByRole('img', { name: /long and short positioning for Leveraged Funds/i })).toBeInTheDocument();
    expect(series().map((path) => path.dataset.series)).toEqual(['long', 'short']);
    const [long] = bars(seriesPath('long'));
    const [short] = bars(seriesPath('short'));
    expect(short.top).toBeCloseTo(long.bottom, 1);
    expect(long.x).toBe(short.x);
  });

  it('breaks the price line across missing prices and omits it when no price exists', () => {
    const history = makeCotHistory({ weekCount: 20 });
    history.weeks[8].price_close = null;
    const { unmount } = renderChart(history);
    expect(screen.getByTestId('cot-price-line').getAttribute('d').match(/M/g)).toHaveLength(2);
    expect(screen.getByText('Price')).toBeInTheDocument();
    unmount();

    history.weeks.forEach((week) => { week.price_close = null; });
    renderChart(history);
    expect(screen.queryByTestId('cot-price-line')).not.toBeInTheDocument();
    expect(screen.queryByText('Price')).not.toBeInTheDocument();
    expect(series()).toHaveLength(5);
  });

  it('shows the week tooltip on hover and hides it on pointer leave', () => {
    renderChart(makeCotHistory());
    const svg = screen.getByTestId('cot-positioning-svg');

    fireEvent.pointerMove(svg, { clientX: 10000 });
    const tooltip = screen.getByTestId('cot-tooltip');
    const lastDate = makeCotHistory().weeks.at(-1).report_date;
    expect(within(tooltip).getByText(lastDate)).toBeInTheDocument();
    expect(within(tooltip).getByText('Leveraged Funds: Long 1,153 · Short 1,000 · Net 153 · 3Y 75%')).toBeInTheDocument();
    expect(within(tooltip).getByText('Open interest: 10,000')).toBeInTheDocument();
    expect(within(tooltip).getByText(`Price: 151 (${lastDate}) · Exact future`)).toBeInTheDocument();

    fireEvent.pointerLeave(svg);
    expect(screen.queryByTestId('cot-tooltip')).not.toBeInTheDocument();

    const oi = screen.getByTestId('cot-oi-svg');
    fireEvent.pointerMove(oi, { clientX: 0 });
    const oiTooltip = screen.getByTestId('cot-oi-tooltip');
    expect(within(oiTooltip).getByText(makeCotHistory().weeks[0].report_date)).toBeInTheDocument();
    expect(within(oiTooltip).getByText('Open interest: 10,000')).toBeInTheDocument();
    expect(screen.queryByTestId('cot-tooltip')).not.toBeInTheDocument();
    fireEvent.pointerLeave(oi);
    expect(screen.queryByTestId('cot-oi-tooltip')).not.toBeInTheDocument();
  });

  it('draws 260 weeks as one path per series instead of one node per bar', () => {
    renderChart(makeCotHistory({ weekCount: 260, range: '5y' }));
    const svg = screen.getByTestId('cot-positioning-svg');

    expect(series()).toHaveLength(5);
    series().forEach((path) => expect(bars(path)).toHaveLength(260));
    expect(bars(screen.getByTestId('cot-oi-bars'))).toHaveLength(260);
    expect(svg.querySelectorAll('rect')).toHaveLength(0);
    expect(svg.querySelectorAll('*').length).toBeLessThan(60);
  });
});
