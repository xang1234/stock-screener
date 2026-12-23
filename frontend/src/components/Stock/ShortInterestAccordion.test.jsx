import { fireEvent, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import ShortInterestAccordion from './ShortInterestAccordion';

const getStockShortInterest = vi.fn();
const refreshStockShortInterest = vi.fn();

vi.mock('../../api/shortInterest', () => ({
  getStockShortInterest: (...args) => getStockShortInterest(...args),
  refreshStockShortInterest: (...args) => refreshStockShortInterest(...args),
}));

const history = [
  { settlement_date: '2026-11-14', short_interest: 100_000_000, days_to_cover: 1.5 },
  { settlement_date: '2026-11-28', short_interest: 120_000_000, days_to_cover: 2.0 },
];

const finraSummary = {
  source: 'finra',
  settlement_date: '2026-11-28',
  short_interest: 120_000_000,
  short_pct_shares: 0.8,
  days_to_cover: 2.0,
  change_shares: 20_000_000,
  change_pct: 20.0,
};

const response = (overrides = {}) => ({
  symbol: 'AAPL',
  finra_configured: true,
  sec_configured: true,
  summary: { source: 'none' },
  history: [],
  ftd_history: [],
  ...overrides,
});

const expand = () => fireEvent.click(screen.getByText('Short Interest & Fails-to-Deliver'));

describe('ShortInterestAccordion', () => {
  beforeEach(() => {
    getStockShortInterest.mockReset();
    refreshStockShortInterest.mockReset();
  });

  it('loads only when expanded and renders the FINRA summary and both charts', async () => {
    getStockShortInterest.mockResolvedValue(
      response({
        summary: finraSummary,
        history,
        ftd_history: [{ settlement_date: '2026-12-01', quantity: 2000, price: 190.5 }],
      }),
    );
    renderWithProviders(<ShortInterestAccordion symbol="AAPL" />);

    expect(getStockShortInterest).not.toHaveBeenCalled();
    expand();

    expect(await screen.findByText('FINRA')).toBeInTheDocument();
    expect(getStockShortInterest).toHaveBeenCalledWith('AAPL');
    expect(screen.getByText('120.0M')).toBeInTheDocument();
    expect(screen.getByText('0.80%')).toBeInTheDocument();
    expect(screen.getByText('2.00')).toBeInTheDocument();
    expect(screen.getByText('+20.0%')).toBeInTheDocument();
    expect(screen.getByText('FINRA short interest (bi-monthly)')).toBeInTheDocument();
    expect(screen.getByText('SEC fails-to-deliver (daily)')).toBeInTheDocument();
  });

  it('shows the fundamentals snapshot without charts and disables refresh when FINRA is unconfigured', async () => {
    getStockShortInterest.mockResolvedValue(
      response({
        finra_configured: false,
        summary: { source: 'fundamentals_snapshot', short_interest: 90_000_000, short_pct_shares: 0.6, days_to_cover: 1.4 },
      }),
    );
    renderWithProviders(<ShortInterestAccordion symbol="AAPL" />);

    expand();

    expect(await screen.findByText('Snapshot')).toBeInTheDocument();
    expect(screen.getByText('90.0M')).toBeInTheDocument();
    expect(screen.queryByText('Change vs Prior Report')).not.toBeInTheDocument();
    expect(screen.queryByText('FINRA short interest (bi-monthly)')).not.toBeInTheDocument();
    expect(screen.queryByText('SEC fails-to-deliver (daily)')).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Refresh' })).toBeDisabled();
  });

  it.each([
    ['shares_outstanding', '% of Shares'],
    ['float', '% of Float'],
    [undefined, '% Shorted'],
  ])('labels the short percentage by its %s basis', async (basis, label) => {
    getStockShortInterest.mockResolvedValue(response({ summary: { ...finraSummary, short_pct_basis: basis } }));
    renderWithProviders(<ShortInterestAccordion symbol="AAPL" />);

    expand();

    expect((await screen.findByText(label)).parentElement).toHaveTextContent(`${label}0.80%`);
  });

  it('explains the credentials when there is no data and FINRA is unconfigured', async () => {
    getStockShortInterest.mockResolvedValue(response({ finra_configured: false }));
    renderWithProviders(<ShortInterestAccordion symbol="AAPL" />);

    expand();

    expect(await screen.findByText(/Set FINRA_CLIENT_ID and FINRA_CLIENT_SECRET/)).toBeInTheDocument();
    expect(screen.getByText('No data')).toBeInTheDocument();
  });

  it('refreshes from FINRA and shows the returned reports', async () => {
    getStockShortInterest.mockResolvedValue(response());
    refreshStockShortInterest.mockResolvedValue(response({ summary: finraSummary, history }));
    renderWithProviders(<ShortInterestAccordion symbol="AAPL" />);

    expand();
    expect(await screen.findByText(/Use Refresh to fetch it from FINRA/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));

    await waitFor(() => expect(screen.getByText('FINRA')).toBeInTheDocument());
    expect(refreshStockShortInterest).toHaveBeenCalledWith('AAPL');
    expect(screen.getByText('FINRA short interest (bi-monthly)')).toBeInTheDocument();
  });
});
