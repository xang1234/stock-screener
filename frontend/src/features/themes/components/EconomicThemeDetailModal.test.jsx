import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import EconomicThemeDetailModal from './EconomicThemeDetailModal';

const ranked = (percentile, rank) => ({
  eligible: true, reason: null, percentile, rank, tied_count: 1, rank_reason: null,
});

// A research detail response (backend/app/services/theme_research.py).
const detail = {
  generation_id: 'generation-1',
  requested_economic_theme_id: 'theme-1',
  economic_theme_id: 'theme-1',
  ranking_cohorts: { broad_confirmation: { status: 'known', size: 12 } },
  theme: {
    economic_theme_id: 'theme-1',
    display_name: 'AI Memory',
    definition: 'Memory demand caused by AI infrastructure investment.',
    mechanism: 'Accelerator deployments increase high-bandwidth memory demand.',
    lifecycle: 'active',
    aliases: ['HBM'],
    facets: [{ dimension: 'technology', value: 'ai', display_value: 'AI' }],
    rankings: {
      technical_attention: ranked(91, 2),
      fundamental_attention: {
        eligible: false, reason: 'no_selected_support', percentile: null, rank: null, tied_count: null,
        rank_reason: 'not_eligible',
      },
      narrative_attention: {
        eligible: null, reason: 'not_computed', percentile: null, rank: null, tied_count: null,
        rank_reason: 'eligibility_unknown',
      },
      emerging: ranked(74, 3),
      broad_confirmation: ranked(88, 2),
    },
    evidence: { direct_observation_count: 4, derived_observation_count: 0, source_family_count: null },
    relationships: [{ kind: 'specialization', related_display_name: 'Semiconductors' }],
    signals: [{ signal_kind: 'breakout', canonical_symbol: 'MU' }],
    developments: [{ classification: 'capacity expansion', analysis_channel: 'narrative' }],
    exposures: [{
      security_id: 1,
      canonical_symbol: 'MU',
      market: 'US',
      exposures: [
        { exposure_id: 'e1', exposure_kind: 'direct' },
        { exposure_id: 'e2', exposure_kind: 'direct' },
        { exposure_id: 'e3', exposure_kind: 'supplier' },
      ],
    }],
  },
};

describe('EconomicThemeDetailModal', () => {
  it('shows global identity, five ranking views, provenance, and structured evidence', () => {
    render(<EconomicThemeDetailModal open detail={detail} onClose={vi.fn()} />);

    expect(screen.getByRole('dialog')).toHaveTextContent('AI Memory');
    expect(screen.getByText(/Identity theme-1/)).toBeInTheDocument();
    expect(screen.getByText(/Generation generation-1/)).toBeInTheDocument();
    for (const label of [
      'Technical Attention',
      'Fundamental Attention',
      'Narrative Attention',
      'Emerging',
      'Broad Confirmation',
    ]) {
      expect(screen.getByText(label)).toBeInTheDocument();
    }
    expect(screen.getByTestId('metric-broad_confirmation')).toHaveTextContent('#288 pct · of 12');
    expect(screen.getByTestId('metric-fundamental_attention')).toHaveTextContent('Limited evidence');
    expect(screen.getByTestId('metric-narrative_attention')).toHaveTextContent('Unavailable');
    expect(screen.getByText(/Direct evidence: 4/)).toBeInTheDocument();
    expect(screen.getByText(/Derived evidence: 0/)).toBeInTheDocument();
    expect(screen.getByText(/Independent source families: unavailable/)).toBeInTheDocument();
    expect(screen.getByText(/technology: AI/)).toBeInTheDocument();
    expect(screen.getByText('specialization · Semiconductors')).toBeInTheDocument();
    expect(screen.getByText(/breakout.*MU/i)).toBeInTheDocument();
    expect(screen.getByText(/capacity expansion/i)).toBeInTheDocument();
    expect(screen.getByText('MU · US · direct, supplier')).toBeInTheDocument();
  });

  it('names the theme while its detail loads and retries a failed load', () => {
    const onRetry = vi.fn();
    const { rerender } = render(
      <EconomicThemeDetailModal open title="AI Memory" onRetry={onRetry} onClose={vi.fn()} />,
    );
    expect(screen.getByRole('dialog')).toHaveTextContent('AI Memory');
    expect(screen.getByLabelText('Loading theme')).toBeInTheDocument();

    rerender(
      <EconomicThemeDetailModal open title="AI Memory" error={new Error('down')} onRetry={onRetry} onClose={vi.fn()} />,
    );
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));
    expect(onRetry).toHaveBeenCalledOnce();
  });

  it('closes through the dialog action', () => {
    const onClose = vi.fn();
    render(<EconomicThemeDetailModal open detail={detail} onClose={onClose} />);
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(onClose).toHaveBeenCalledOnce();
  });
});
