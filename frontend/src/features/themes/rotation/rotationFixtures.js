// Test payloads shaped like GET /v1/economic-themes/rotation.
export const FUND = 'fundamental_attention';
export const TECH = 'technical_attention';
export const NEWS = 'narrative_attention';

export const change = (value, extra = {}) => ({
  percentile_change: value,
  rank_change: null,
  baseline_percentile: null,
  baseline_rank: null,
  reason: value == null ? 'channel_unavailable' : null,
  ...extra,
});

const asChange = (value) => (value !== null && typeof value === 'object' ? value : change(value));

// A channel is a percentile, or { p, d7, d28, rank } where d7/d28 are
// percentile-point changes or whole change records.
function channel(spec) {
  const { p = null, d7 = null, d28 = null, rank = null } = spec !== null && typeof spec === 'object' ? spec : { p: spec };
  return {
    percentile: p,
    rank,
    tied_count: rank ? 1 : null,
    reason: p == null ? 'no_selected_support' : null,
    changes: { '7d': asChange(d7), '28d': asChange(d28) },
  };
}

export function rotationTheme(id, {
  fund = null, tech = null, news = null, members = 3, trail = [], strength = {},
} = {}) {
  return {
    economic_theme_id: id,
    display_name: `Theme ${id}`,
    lifecycle: 'established',
    member_count: members,
    market_member_count: members,
    channels: { [FUND]: channel(fund), [TECH]: channel(tech), [NEWS]: channel(news), broad_confirmation: channel(null) },
    trail,
    market_strength: {
      as_of_date: '2026-12-11',
      benchmark_symbol: 'SPY',
      rel_return_21d: null,
      rel_return_21d_reason: 'insufficient_history',
      rel_return_63d: null,
      rel_return_63d_reason: 'insufficient_history',
      median_rs: null,
      median_rs_reason: null,
      eligible_count: members,
      priced_count: members,
      reason: null,
      ...strength,
    },
  };
}

export function trailPoint(day, fund, tech, { news = null, newsRank = null, breakBefore = null } = {}) {
  return {
    generation_id: `generation-${day}`,
    published_at: `2026-12-${String(day).padStart(2, '0')}T14:30:00+00:00`,
    fundamental_percentile: fund,
    technical_percentile: tech,
    narrative_percentile: news,
    narrative_rank: newsRank,
    broad_confirmation_rank: null,
    break_before: breakBefore,
  };
}

export function rotationPayload(themes, overrides = {}) {
  const cohort = { status: 'known', size: themes.length };
  return {
    rotation_contract_version: 'economic-theme-rotation-v1',
    generation_id: 'generation-1',
    published_at: '2026-12-12T14:30:00+00:00',
    as_of: '2026-12-12T15:00:00+00:00',
    market: 'US',
    reason: null,
    ranking_cohorts: { [FUND]: cohort, [TECH]: cohort, [NEWS]: cohort, broad_confirmation: cohort },
    windows: {
      '7d': {
        days: 7,
        target_at: '2026-12-05T14:30:00+00:00',
        baseline_generation_id: 'generation-0',
        baseline_published_at: '2026-12-04T14:30:00+00:00',
        ranking_cohorts: {
          [FUND]: { status: 'known', size: 40 },
          [TECH]: { status: 'known', size: 38 },
          [NEWS]: { status: 'known', size: 51 },
        },
        reason: null,
      },
      '28d': {
        days: 28,
        target_at: '2026-11-14T14:30:00+00:00',
        baseline_generation_id: null,
        baseline_published_at: null,
        ranking_cohorts: null,
        reason: 'baseline_unavailable',
      },
    },
    market_strength: { calc_version: 'economic-theme-basket-v1', last_completed_session: '2026-12-11', reason: null },
    themes,
    ...overrides,
  };
}
