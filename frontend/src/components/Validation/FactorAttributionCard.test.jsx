import { screen, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import FactorAttributionCard from './FactorAttributionCard';

const getFactorAttribution = vi.fn();

vi.mock('../../api/validation', () => ({
  getFactorAttribution: (...args) => getFactorAttribution(...args),
}));
// jsdom lays nothing out, so a ResponsiveContainer chart is 0 wide and draws no axis; give it a size.
vi.mock('recharts', async (importOriginal) => {
  const [recharts, { cloneElement }] = await Promise.all([importOriginal(), import('react')]);
  return { ...recharts, ResponsiveContainer: ({ children }) => cloneElement(children, { width: 600, height: 220 }) };
});

const DATES = ['2025-10-14', '2025-10-15', '2025-10-16'];
// Replay picks at 20 sessions on the live database, 2026-11-29; growth cut to three days.
const REPLAY_20 = {
  status: 'ok',
  factors_through: '2026-09-30',
  start: '2025-10-14',
  end: '2026-11-27',
  n_days: 283,
  avg_holdings: 35.8,
  days_after_factors: 41,
  fit_days: 242,
  growth: { dates: DATES, picks: [1.01, 1.03, 1.054], market: [1.0, 1.1, 1.2] },
  fits: [
    { model: 'capm', alpha_daily: -0.00019228, alpha_annualized_pct: -4.73, alpha_t: -0.333, loadings: { mkt_rf: 0.945 }, t_stats: { mkt_rf: 9.71 }, r_squared: 0.397, n_days: 242, hac_lags: 4, expected: [1.0, 1.02, 1.04] },
    { model: 'ff3', alpha_daily: -0.00032794, alpha_annualized_pct: -7.93, alpha_t: -0.689, loadings: { mkt_rf: 0.926, smb3: 0.869, hml: 0.411 }, t_stats: { mkt_rf: 9.85, smb3: 8.15, hml: 4.77 }, r_squared: 0.588, n_days: 242, hac_lags: 4, expected: [1.0, 1.03, 1.06] },
    { model: 'carhart4', alpha_daily: -0.00043045, alpha_annualized_pct: -10.28, alpha_t: -0.914, loadings: { mkt_rf: 0.79, smb3: 0.971, hml: 0.423, mom: 0.229 }, t_stats: { mkt_rf: 8.83, smb3: 8.95, hml: 5.55, mom: 5.47 }, r_squared: 0.634, n_days: 242, hac_lags: 4, expected: [1.0, 1.04, 1.08] },
    {
      model: 'ff5_mom',
      alpha_daily: -0.0004896,
      alpha_annualized_pct: -11.61,
      alpha_t: -1.033,
      loadings: { mkt_rf: 0.719, smb: 0.975, hml: 0.253, rmw: -0.174, cma: -0.065, mom: 0.19 },
      t_stats: { mkt_rf: 7.51, smb: 9.05, hml: 2.64, rmw: -1.89, cma: -0.62, mom: 5.09 },
      r_squared: 0.649,
      n_days: 242,
      hac_lags: 4,
      expected: [1.0, 1.05, 1.1],
    },
  ],
};
const SIX = REPLAY_20.fits[3];

const renderCard = (data, sourceKind = 'replay_pick') => {
  getFactorAttribution.mockResolvedValue(data);
  return renderWithProviders(<FactorAttributionCard sourceKind={sourceKind} market="US" />);
};
const exposureRows = () => within(screen.getByRole('list', { name: 'Factor exposures' }))
  .getAllByRole('listitem')
  .map((row) => row.textContent);
const yTicks = () => [...document.querySelectorAll('.recharts-yAxis .recharts-cartesian-axis-tick-value')].map((tick) => tick.textContent);
const follows = (earlier, later) => Boolean(earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING);

describe('FactorAttributionCard', () => {
  beforeEach(() => {
    getFactorAttribution.mockReset();
  });

  it('asks about the picks it shows, then answers with the all-six alpha, its range and a sentence from the numbers', async () => {
    renderCard(REPLAY_20);

    const alpha = await screen.findByText('−11.6%');
    expect(screen.getByRole('heading', { name: 'Do Minervini replay picks beat the market after adjusting for risk?' })).toBeInTheDocument();
    expect(screen.getByText('Not significant')).toBeInTheDocument();
    // Daily alpha -0.04896% +/- 1.96 x 0.0474%, each end compounded over 252 days.
    expect(screen.getByText('95% range −30.1% to +11.7% a year')).toBeInTheDocument();
    // The two largest significant tilts are size (0.975) and market (0.719).
    expect(screen.getByText('Mostly explained by small-cap and market exposure; the gap is within noise.')).toBeInTheDocument();
    // Answer, then why, then method.
    const drivers = screen.getByRole('heading', { name: 'What drives the returns' });
    expect(follows(alpha, drivers)).toBe(true);
    expect(follows(drivers, screen.getByRole('button', { name: 'How this is calculated' }))).toBe(true);
    expect(getFactorAttribution).toHaveBeenCalledWith('replay_pick', 'US', 20);
  });

  it('names scan picks in the question for the scan source', async () => {
    renderCard(REPLAY_20, 'scan_pick');

    expect(await screen.findByRole('heading', { name: 'Do scan picks beat the market after adjusting for risk?' })).toBeInTheDocument();
  });

  it('lists exposures by size with what each sign means, its loading and t-stat, and how much they explain', async () => {
    renderCard(REPLAY_20);
    await screen.findByText('−11.6%');

    expect(exposureRows()).toEqual([
      'Size behaves like small caps0.97 t 9.1',
      'Market moves with the market0.72 t 7.5',
      'Value leans cheap (value) stocks0.25 t 2.6',
      'Momentum rides recent winners0.19 t 5.1',
      'Profitability leans less profitable firms−0.17 t −1.9',
      'Investment leans fast-expanding firms−0.07 t −0.6',
    ]);
    expect(screen.getByText('Explains 65% of daily moves')).toBeInTheDocument();
    expect(screen.getByText(/Solid bars are significant \(\|t\| ≥ 1\.96\); faded bars could be noise\./)).toBeInTheDocument();
    expect(screen.queryByText('significant')).not.toBeInTheDocument();
  });

  it('uses |t| >= 1.96 as the one cutoff for the alpha and for the tilts the sentence names', async () => {
    renderCard({
      ...REPLAY_20,
      fits: [{
        ...SIX,
        alpha_daily: 0.001,
        alpha_annualized_pct: 28.6,
        alpha_t: 1.96,
        loadings: { mkt_rf: 0.9, smb: 0.5 },
        t_stats: { mkt_rf: 1.95, smb: 1.97 },
      }],
    });

    expect(await screen.findByText('+28.6%')).toBeInTheDocument();
    expect(screen.getByText('Significant')).toBeInTheDocument();
    expect(screen.getByText('Beat what small-cap exposure explains, by more than noise.')).toBeInTheDocument();
  });

  it('names the tilts the fit is surest of, not the largest loadings', async () => {
    renderCard({
      ...REPLAY_20,
      fits: [{
        ...SIX,
        loadings: { mkt_rf: 0.9, rmw: -1.4, cma: 1.2 },
        t_stats: { mkt_rf: 12.0, rmw: -2.2, cma: 2.1 },
      }],
    });

    expect(await screen.findByText('Mostly explained by market and low-profitability exposure; the gap is within noise.')).toBeInTheDocument();
    // The rows keep their order by loading, so each bar is no longer than the one above it.
    expect(exposureRows().map((row) => row.split(' ')[0])).toEqual(['Profitability', 'Investment', 'Market']);
  });

  it.each([
    [0.001, 2.5, 'No factor stands out, and the picks beat what their exposures predict, by more than noise.'],
    [-0.001, -2.5, 'No factor stands out, and the picks trailed what their exposures predict, by more than noise.'],
  ])('compares a significant alpha %s with what the exposures predict, not with zero', async (alphaDaily, alphaT, sentence) => {
    // The picks lost money, so a gain would contradict the chart.
    const growth = { ...REPLAY_20.growth, picks: [0.99, 0.97, 0.95] };
    renderCard({
      ...REPLAY_20,
      growth,
      fits: [{ ...SIX, alpha_daily: alphaDaily, alpha_t: alphaT, loadings: { mkt_rf: 0.1 }, t_stats: { mkt_rf: 0.4 } }],
    });

    expect(await screen.findByText(sentence)).toBeInTheDocument();
  });

  it('says so when no factor is significant', async () => {
    renderCard({ ...REPLAY_20, fits: [{ ...SIX, loadings: { mkt_rf: 0.1 }, t_stats: { mkt_rf: 0.4 } }] });

    expect(await screen.findByText('No factor stands out, and the gap is within noise.')).toBeInTheDocument();
  });

  it('draws growth of 100, in no currency, for the picks, the market and the chosen model, and redraws the expected line per model', async () => {
    const user = userEvent.setup();
    renderCard(REPLAY_20);
    await screen.findByText('−11.6%');

    expect(screen.getByRole('heading', { name: 'Growth of 100' })).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'Growth of 100 from 2025-10-14 to 2025-10-16: picks 105, expected from exposures 110, market 120.' }))
      .toBeInTheDocument();
    expect(screen.getByText('Expected from exposures 110')).toBeInTheDocument();
    expect(yTicks()).toEqual(['100', '105', '110', '115', '120']);
    expect(screen.getByText('The gap between picks and expected is roughly the alpha. Day-to-day noise also drags the picks line down a little as it compounds.'))
      .toBeInTheDocument();
    expect(screen.queryByText(/\$/)).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: 'How this is calculated' }));
    await user.click(screen.getByRole('button', { name: 'Market only' }));

    expect(screen.getByText('Expected from exposures 104')).toBeInTheDocument();
    expect(screen.getByText('Picks 105')).toBeInTheDocument();
  });

  it.each([
    // 1.1 x 100 is 110.00000000000001 in floating point, which would round up to a spare 115.
    ['a loss and a gain, with no spare tick past them', [0.95, 1.0, 1.1], ['95', '100', '105', '110']],
    // A step of 250 or 500 skips 100, so the multiples within a step of it make room for its label.
    ['past 10x, in at most six ticks', [1.2, 4.0, 11.5], ['100', '500', '750', '1000', '1250']],
    ['past 20x, in at most six ticks', [1.0, 5.0, 21.0], ['100', '1000', '1500', '2000', '2500']],
    ['past the listed steps, in at most six ticks', [1.0, 10.0, 10000.0], ['100', '400000', '600000', '800000', '1000000']],
  ])('labels the growth axis for %s, always with 100', async (_, picks, ticks) => {
    renderCard({ ...REPLAY_20, growth: { ...REPLAY_20.growth, picks, market: [1.0, 1.0, 1.0] }, fits: [{ ...SIX, expected: [1.0, 1.0, 1.0] }] });
    await screen.findByText('−11.6%');

    expect(yTicks()).toEqual(ticks);
  });

  it.each([
    ['no growth', { growth: undefined, fits: REPLAY_20.fits.map((fit) => ({ ...fit, expected: undefined })) }],
    ['growth with no days', { growth: { dates: [], picks: [], market: [] }, fits: REPLAY_20.fits.map((fit) => ({ ...fit, expected: [] })) }],
    ['an expected line of another length', { fits: REPLAY_20.fits.map((fit) => ({ ...fit, expected: [1.0, 1.01] })) }],
  ])('leaves the chart out for a result with %s and still answers', async (_, fields) => {
    renderCard({ ...REPLAY_20, ...fields });
    await screen.findByText('−11.6%');

    expect(screen.queryByRole('heading', { name: 'Growth of 100' })).not.toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'What drives the returns' })).toBeInTheDocument();
  });

  it('keeps the model choice and the fine print under How this is calculated', async () => {
    const user = userEvent.setup();
    renderCard(REPLAY_20);
    await screen.findByText('−11.6%');

    const toggle = screen.getByRole('button', { name: 'How this is calculated' });
    await user.click(toggle);

    expect(screen.getByRole('region', { name: 'How this is calculated' })).toHaveAttribute('id', toggle.getAttribute('aria-controls'));
    const models = within(screen.getByRole('group', { name: 'Factor model' })).getAllByRole('button');
    expect(models.map((button) => button.textContent)).toEqual(['Market only', '+ Size & value', '+ Momentum', 'All six']);
    expect(models.map((button) => button.getAttribute('title')))
      .toEqual(['CAPM', 'Fama-French three-factor', 'Carhart four-factor', 'Fama-French five-factor plus momentum']);
    expect(screen.getByRole('button', { name: 'All six' })).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('Every pick is held 20 sessions. The picks held each day form one equal-weight portfolio, and its daily return'
      + ' above the risk-free rate is regressed on Fama-French factors.')).toBeInTheDocument();
    expect(screen.getByText('242 trading days, 35.8 holdings a day on average. Uses factor data through 2026-09-30 (Ken French, monthly).'
      + ' 41 portfolio days after that are left out.')).toBeInTheDocument();
    expect(screen.getByText(/today's universe \(survivor bias\)/)).toBeInTheDocument();
  });

  it('leaves out survivor bias for scan picks and a count of days left out when none are', async () => {
    const user = userEvent.setup();
    renderCard({ ...REPLAY_20, days_after_factors: 0 }, 'scan_pick');
    await screen.findByText('−11.6%');

    await user.click(screen.getByRole('button', { name: 'How this is calculated' }));

    expect(screen.getByText('242 trading days, 35.8 holdings a day on average. Uses factor data through 2026-09-30 (Ken French, monthly).'))
      .toBeInTheDocument();
    expect(screen.getByText('Daily returns without the stop-loss the stats above apply. US only.')).toBeInTheDocument();
  });

  it('switches model on the client and holding period through the API', async () => {
    const user = userEvent.setup();
    renderCard(REPLAY_20);
    await screen.findByText('−11.6%');
    await user.click(screen.getByRole('button', { name: 'How this is calculated' }));

    await user.click(screen.getByRole('button', { name: 'Market only' }));

    expect(screen.getByText('−4.7%')).toBeInTheDocument();
    expect(screen.queryByText('Size')).not.toBeInTheDocument();

    // FF3 loads on the three-factor SMB, which reads as the same size factor.
    await user.click(screen.getByRole('button', { name: '+ Size & value' }));

    expect(screen.getByText('−7.9%')).toBeInTheDocument();
    expect(screen.getByText('Size')).toBeInTheDocument();
    expect(screen.queryByText('smb3')).not.toBeInTheDocument();

    await user.click(within(screen.getByRole('group', { name: 'Holding period' })).getByRole('button', { name: '5 sessions' }));

    expect(getFactorAttribution).toHaveBeenLastCalledWith('replay_pick', 'US', 5);
  });

  it.each([
    [
      { status: 'insufficient_overlap', factors_through: '2026-09-30', start: '2026-10-14', end: '2026-11-27', n_days: 32, avg_holdings: 32.1, days_after_factors: 32, fit_days: 0, fits: [] },
      'Waiting for factor data',
      /0 of 32 portfolio days have Ken French data through 2026-09-30; the fit needs 30\./,
    ],
    [
      { status: 'insufficient_overlap', factors_through: '2026-09-30', n_days: 40, avg_holdings: 12, days_after_factors: 0, fit_days: 29, fits: [] },
      'Sample too short',
      /^29 of 40 portfolio days have every factor; the fit needs 30\.$/,
    ],
    [
      { status: 'insufficient_overlap', factors_through: '2026-09-30', n_days: 10, avg_holdings: 5, days_after_factors: 10, fit_days: 0, fits: [] },
      'Sample too short',
      /^0 of 10 portfolio days have every factor; the fit needs 30\.$/,
    ],
    [
      { status: 'degenerate_fit', factors_through: '2026-09-30', n_days: 60, avg_holdings: 3, days_after_factors: 0, fit_days: 60, fits: [] },
      'No stable fit',
      /60 days have every factor, but the regression has no finite answer/,
    ],
    [{ status: 'no_picks', factors_through: '2026-09-30', n_days: 0, days_after_factors: 0, fits: [] }, 'No picks yet', /No stored pick/],
    [{ status: 'no_factor_data', n_days: 0, days_after_factors: 0, fits: [] }, 'No factor data yet', /refresh weekly/],
    [{ status: 'unsupported_source', n_days: 0, days_after_factors: 0, fits: [] }, 'Not available for this source', /scan picks and replay picks/],
  ])('shows an empty state for %o', async (data, title, detail) => {
    renderCard(data, 'scan_pick');

    expect(await screen.findByText(title)).toBeInTheDocument();
    expect(screen.getByText(detail)).toBeInTheDocument();
    expect(screen.queryByText(/a year/)).not.toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'How this is calculated' })).not.toBeInTheDocument();
  });
});
