import { screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import StaticFilingsSection from './StaticFilingsSection';

const officerEvent = {
  accession_number: '0000320193-26-000050',
  form: '8-K',
  filed_date: '2026-12-01',
  primary_event_type: 'officer_change',
  primary_label: 'Director or Officer Change',
  item_codes: ['5.02', '9.01'],
  filing_url: 'https://www.sec.gov/Archives/edgar/data/320193/000032019326000050/a8k.htm',
};

const finraShortInterest = {
  summary: {
    source: 'finra',
    settlement_date: '2026-11-28',
    short_interest: 120000000,
    short_pct_shares: 12,
    short_pct_basis: 'shares_outstanding',
    days_to_cover: 2,
    change_pct: 20,
  },
  history: [{ settlement_date: '2026-11-28', short_interest: 120000000 }],
  ftd_history: [
    { settlement_date: '2026-12-01', quantity: 1500 },
    { settlement_date: '2026-12-02', quantity: 700000 },
  ],
};

describe('StaticFilingsSection', () => {
  it('renders nothing without filings context', () => {
    const { container } = renderWithProviders(<StaticFilingsSection />);
    expect(container).toBeEmptyDOMElement();
    renderWithProviders(<StaticFilingsSection secEvents={[]} shortInterest={{}} />);
    expect(screen.queryByTestId('static-filings-section')).not.toBeInTheDocument();
  });

  it('lists 8-K events with item chips and an external filing link', () => {
    renderWithProviders(<StaticFilingsSection secEvents={[officerEvent]} />);

    expect(screen.getByText('RECENT SEC 8-K EVENTS')).toBeInTheDocument();
    expect(screen.getByText('2026-12-01')).toBeInTheDocument();
    expect(screen.getByText('Director or Officer Change')).toBeInTheDocument();
    expect(screen.getByText('Item 5.02')).toBeInTheDocument();
    expect(screen.getByText('Item 9.01')).toBeInTheDocument();
    const link = screen.getByRole('link', { name: 'View filing' });
    expect(link).toHaveAttribute('href', officerEvent.filing_url);
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
    expect(screen.queryByText(/SHORT INTEREST/)).not.toBeInTheDocument();
  });

  it('shows short-interest KPIs and the latest fails-to-deliver', () => {
    renderWithProviders(<StaticFilingsSection shortInterest={finraShortInterest} />);

    expect(screen.getByText(/settled 2026-11-28/)).toBeInTheDocument();
    expect(screen.getByText('120.0M')).toBeInTheDocument();
    expect(screen.getByText('% of Shares').parentElement).toHaveTextContent('% of Shares12.00%');
    expect(screen.getByText('2.00')).toBeInTheDocument();
    expect(screen.getByText('Change vs Prior Report')).toBeInTheDocument();
    expect(screen.getByText('Latest FTD (2026-12-02)')).toBeInTheDocument();
    expect(screen.getByText('700K')).toBeInTheDocument();
    expect(screen.queryByText('RECENT SEC 8-K EVENTS')).not.toBeInTheDocument();
  });

  it('shows fails-to-deliver alone when there is no short-interest summary', () => {
    renderWithProviders(
      <StaticFilingsSection shortInterest={{ ftd_history: [{ settlement_date: '2026-12-02', quantity: 900 }] }} />
    );

    expect(screen.getByText('Latest FTD (2026-12-02)')).toBeInTheDocument();
    expect(screen.getByText('900')).toBeInTheDocument();
    expect(screen.queryByText('Days to Cover')).not.toBeInTheDocument();
  });
});
