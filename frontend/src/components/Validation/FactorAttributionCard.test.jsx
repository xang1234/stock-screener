import { screen } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import FactorAttributionCard from './FactorAttributionCard';

const getFactorAttribution = vi.fn();

vi.mock('../../api/validation', () => ({
  getFactorAttribution: (...args) => getFactorAttribution(...args),
}));

// Replay picks at 20 sessions on the live database, 2026-11-29.
const REPLAY_20 = {
  status: 'ok',
  factors_through: '2026-09-30',
  start: '2025-10-14',
  end: '2026-11-27',
  n_days: 283,
  avg_holdings: 35.8,
  days_after_factors: 41,
  fits: [
    { model: 'capm', alpha_daily: -0.00019228, alpha_annualized_pct: -4.73, alpha_t: -0.333, loadings: { mkt_rf: 0.945 }, t_stats: { mkt_rf: 9.71 }, r_squared: 0.397, n_days: 242, hac_lags: 4 },
    { model: 'ff3', alpha_daily: -0.00032794, alpha_annualized_pct: -7.93, alpha_t: -0.689, loadings: { mkt_rf: 0.926, smb3: 0.869, hml: 0.411 }, t_stats: { mkt_rf: 9.85, smb3: 8.15, hml: 4.77 }, r_squared: 0.588, n_days: 242, hac_lags: 4 },
    { model: 'carhart4', alpha_daily: -0.00043045, alpha_annualized_pct: -10.28, alpha_t: -0.914, loadings: { mkt_rf: 0.79, smb3: 0.971, hml: 0.423, mom: 0.229 }, t_stats: { mkt_rf: 8.83, smb3: 8.95, hml: 5.55, mom: 5.47 }, r_squared: 0.634, n_days: 242, hac_lags: 4 },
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
    },
  ],
};

describe('FactorAttributionCard', () => {
  beforeEach(() => {
    getFactorAttribution.mockReset();
  });

  it('leads with the FF5+Mom alpha, its 95% range and verdict, then the loadings', async () => {
    getFactorAttribution.mockResolvedValue(REPLAY_20);

    renderWithProviders(<FactorAttributionCard sourceKind="replay_pick" market="US" />);

    expect(await screen.findByText('-11.6%/yr')).toBeInTheDocument();
    // Daily alpha -0.04896% +/- 1.96 x 0.0474%, each end compounded over 252 days.
    expect(screen.getByText(/95% range -30\.1% to \+11\.7%, not distinguishable from 0 \(t -1\.03\)/)).toBeInTheDocument();
    for (const label of ['Market', 'Size (small caps)', 'Value', 'Profitability', 'Investment', 'Momentum']) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
    // |t| >= 2 for market, size, value and momentum only.
    expect(screen.getAllByText('significant')).toHaveLength(4);
    expect(screen.getByText('Factors explain 65% of daily return swings.')).toBeInTheDocument();
    expect(screen.getByText(/242 days, 35\.8 holdings a day on average, factor data through 2026-09-30 \(Ken French, monthly\)\. 41 portfolio days after that are left out\./)).toBeInTheDocument();
    expect(getFactorAttribution).toHaveBeenCalledWith('replay_pick', 'US', 20);
  });

  it('calls alpha significant at the 95% range cutoff, |t| >= 1.96', async () => {
    const fit = { ...REPLAY_20.fits[3], alpha_daily: 0.001, alpha_annualized_pct: 28.6, alpha_t: 1.98 };
    getFactorAttribution.mockResolvedValue({ ...REPLAY_20, fits: [fit] });

    renderWithProviders(<FactorAttributionCard sourceKind="replay_pick" market="US" />);

    expect(await screen.findByText(/significantly above 0 \(t 1\.98\)/)).toBeInTheDocument();
  });

  it('switches model on the client and horizon through the API', async () => {
    getFactorAttribution.mockResolvedValue(REPLAY_20);
    const user = userEvent.setup();
    renderWithProviders(<FactorAttributionCard sourceKind="replay_pick" market="US" />);
    await screen.findByText('-11.6%/yr');

    await user.click(screen.getByRole('button', { name: 'CAPM' }));

    expect(screen.getByText('-4.7%/yr')).toBeInTheDocument();
    expect(screen.queryByText('Size (small caps)')).not.toBeInTheDocument();

    // FF3 loads on the three-factor SMB, which reads as the same size factor.
    await user.click(screen.getByRole('button', { name: 'FF3' }));

    expect(screen.getByText('-7.9%/yr')).toBeInTheDocument();
    expect(screen.getByText('Size (small caps)')).toBeInTheDocument();
    expect(screen.queryByText('smb3')).not.toBeInTheDocument();

    await user.click(screen.getByRole('button', { name: '5S' }));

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
    getFactorAttribution.mockResolvedValue(data);

    renderWithProviders(<FactorAttributionCard sourceKind="scan_pick" market="US" />);

    expect(await screen.findByText(title)).toBeInTheDocument();
    expect(screen.getByText(detail)).toBeInTheDocument();
    expect(screen.queryByText(/\/yr/)).not.toBeInTheDocument();
  });
});
