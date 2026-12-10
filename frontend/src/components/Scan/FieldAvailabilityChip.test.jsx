import { describe, it, expect, vi } from 'vitest';
import { screen, fireEvent } from '@testing-library/react';
import { renderWithProviders } from '../../test/renderWithProviders';
import FieldAvailabilityChip, { FieldAvailabilityDialog } from './FieldAvailabilityChip';

describe('FieldAvailabilityChip', () => {
  it('renders nothing when field_availability is null and no growth warning', () => {
    const { container } = renderWithProviders(
      <FieldAvailabilityChip fieldAvailability={null} growthMetricBasis={null} />
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('renders nothing when field_availability is empty and growth basis is quarterly_qoq', () => {
    const { container } = renderWithProviders(
      <FieldAvailabilityChip fieldAvailability={{}} growthMetricBasis="quarterly_qoq" />
    );
    expect(container).toBeEmptyDOMElement();
  });

  it('renders count chip for unsupported ownership entries and a dialog with reasons', () => {
    const fa = {
      institutional_ownership: {
        status: 'unsupported',
        reason_code: 'unsupported_market_policy_excludes_canonical_provider',
      },
      short_interest: {
        status: 'unsupported',
        reason_code: 'unsupported_market_policy_excludes_canonical_provider',
      },
    };
    const onOpen = vi.fn();
    renderWithProviders(
      <FieldAvailabilityChip fieldAvailability={fa} growthMetricBasis={null} onOpen={onOpen} />
    );

    const chip = screen.getByTestId('field-availability-chip');
    expect(chip.textContent).toContain('2');
    fireEvent.click(chip);
    expect(onOpen).toHaveBeenCalledTimes(1);

    renderWithProviders(
      <FieldAvailabilityDialog open onClose={vi.fn()} fieldAvailability={fa} growthMetricBasis={null} />
    );
    expect(screen.getByText('Data Availability')).toBeInTheDocument();
    expect(screen.getByText('institutional_ownership')).toBeInTheDocument();
    expect(screen.getByText('short_interest')).toBeInTheDocument();
    // Secondary shows status + reason_code
    expect(
      screen.getAllByText(/unsupported — unsupported_market_policy/).length
    ).toBeGreaterThanOrEqual(1);
  });

  it('renders computed entries (not just unsupported)', () => {
    const fa = {
      eps_growth_qq: {
        status: 'computed',
        reason_code: 'comparable_period_yoy_fallback',
      },
    };
    renderWithProviders(
      <FieldAvailabilityChip fieldAvailability={fa} growthMetricBasis="comparable_period_yoy" />
    );
    const chip = screen.getByTestId('field-availability-chip');
    expect(chip.textContent).toContain('1');
  });

  it('ignores entries with status="available" (server sends them on full-ownership US rows)', () => {
    // Safety net: even if a non-filtered dict leaks through the API, the
    // chip should only count non-available entries.
    const fa = {
      institutional_ownership: { status: 'available', reason_code: null },
      insider_ownership: { status: 'missing', reason_code: 'missing_supported_field_value' },
    };
    renderWithProviders(
      <FieldAvailabilityChip fieldAvailability={fa} growthMetricBasis={null} />
    );
    const chip = screen.getByTestId('field-availability-chip');
    expect(chip.textContent).toContain('1');
  });

  it('renders growth-only cadence warning when field_availability is empty but basis is unavailable', () => {
    renderWithProviders(
      <FieldAvailabilityChip fieldAvailability={null} growthMetricBasis="unavailable" />
    );
    expect(screen.getByTestId('field-availability-chip')).toBeInTheDocument();

    renderWithProviders(
      <FieldAvailabilityDialog open onClose={vi.fn()} fieldAvailability={null} growthMetricBasis="unavailable" />
    );
    expect(screen.getByText(/Growth metrics are unavailable/)).toBeInTheDocument();
  });

  it('click on chip does not bubble up to parent handlers', () => {
    let parentClicks = 0;
    const onOpen = vi.fn();
    const fa = { short_interest: { status: 'unsupported', reason_code: 'x' } };
    renderWithProviders(
      <div onClick={() => { parentClicks += 1; }}>
        <FieldAvailabilityChip fieldAvailability={fa} growthMetricBasis={null} onOpen={onOpen} />
      </div>
    );
    fireEvent.click(screen.getByTestId('field-availability-chip'));
    expect(onOpen).toHaveBeenCalledTimes(1);
    expect(parentClicks).toBe(0);
  });

  it('is a plain label, not a button, when nothing handles a click', () => {
    const fa = { short_interest: { status: 'unsupported', reason_code: 'x' } };
    renderWithProviders(<FieldAvailabilityChip fieldAvailability={fa} growthMetricBasis={null} />);

    expect(screen.getByTestId('field-availability-chip'))
      .toHaveAttribute('aria-label', '1 field unavailable or computed');
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });

  it('closes the dialog from its Close button without bubbling', () => {
    let parentClicks = 0;
    const onClose = vi.fn();
    renderWithProviders(
      <div onClick={() => { parentClicks += 1; }}>
        <FieldAvailabilityDialog open onClose={onClose} fieldAvailability={null} growthMetricBasis="unavailable" />
      </div>
    );
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(onClose).toHaveBeenCalledTimes(1);
    expect(parentClicks).toBe(0);
  });
});
