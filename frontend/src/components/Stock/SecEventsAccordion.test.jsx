import { fireEvent, screen, waitFor } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';

import { renderWithProviders } from '../../test/renderWithProviders';
import SecEventsAccordion from './SecEventsAccordion';

const getStockSecEvents = vi.fn();
const refreshStockSecEvents = vi.fn();

vi.mock('../../api/secEvents', () => ({
  getStockSecEvents: (...args) => getStockSecEvents(...args),
  refreshStockSecEvents: (...args) => refreshStockSecEvents(...args),
}));

const earningsEvent = {
  accession_number: '0000320193-26-000050',
  form: '8-K',
  filed_date: '2026-12-01',
  report_date: '2026-11-30',
  primary_document: 'a8k.htm',
  filing_url: 'https://www.sec.gov/Archives/edgar/data/320193/000032019326000050/a8k.htm',
  item_codes: ['2.02', '9.01'],
  events: [],
  primary_event_type: 'guidance_update',
  primary_label: 'Earnings / Results',
  is_claimable: true,
};

const officerEvent = {
  ...earningsEvent,
  accession_number: '0000320193-26-000048',
  form: '8-K/A',
  filed_date: '2026-11-01',
  item_codes: ['5.02'],
  primary_event_type: 'officer_change',
  primary_label: 'Director or Officer Change',
};

const response = (overrides = {}) => ({
  symbol: 'AAPL',
  configured: true,
  total: 0,
  events: [],
  ...overrides,
});

const expand = () => fireEvent.click(screen.getByText('SEC 8-K Events'));

describe('SecEventsAccordion', () => {
  beforeEach(() => {
    getStockSecEvents.mockReset();
    refreshStockSecEvents.mockReset();
  });

  it('loads events only when expanded and renders chips and filing links', async () => {
    getStockSecEvents.mockResolvedValue(response({ total: 1, events: [earningsEvent] }));
    renderWithProviders(<SecEventsAccordion symbol="AAPL" />);

    expect(getStockSecEvents).not.toHaveBeenCalled();
    expand();

    expect(await screen.findByText('Earnings / Results')).toBeInTheDocument();
    expect(getStockSecEvents).toHaveBeenCalledWith('AAPL');
    expect(screen.getByText('Item 2.02')).toBeInTheDocument();
    expect(screen.getByText('Item 9.01')).toBeInTheDocument();
    const link = screen.getByRole('link', { name: 'View filing' });
    expect(link).toHaveAttribute('href', earningsEvent.filing_url);
    expect(link).toHaveAttribute('target', '_blank');
    expect(link).toHaveAttribute('rel', 'noopener noreferrer');
  });

  it('refreshes from SEC and shows the returned events', async () => {
    getStockSecEvents.mockResolvedValue(response());
    refreshStockSecEvents.mockResolvedValue(response({ total: 2, events: [earningsEvent, officerEvent] }));
    renderWithProviders(<SecEventsAccordion symbol="AAPL" />);

    expand();
    expect(await screen.findByText(/Use Refresh to fetch them/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Refresh' }));

    expect(await screen.findByText('Director or Officer Change')).toBeInTheDocument();
    expect(refreshStockSecEvents).toHaveBeenCalledWith('AAPL');
    expect(screen.getByText('8-K/A')).toBeInTheDocument();
    expect(screen.getByText('2')).toBeInTheDocument();
  });

  it('disables refresh and explains the setting when SEC access is unconfigured', async () => {
    getStockSecEvents.mockResolvedValue(response({ configured: false }));
    renderWithProviders(<SecEventsAccordion symbol="AAPL" />);

    expand();

    await waitFor(() => expect(screen.getByRole('button', { name: 'Refresh' })).toBeDisabled());
    expect(screen.getByText(/Set EXPOSURE_SEC_USER_AGENT/)).toBeInTheDocument();
    expect(refreshStockSecEvents).not.toHaveBeenCalled();
  });
});
