import { MemoryRouter } from 'react-router-dom';
import { act, fireEvent, screen, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import FollowingInbox from './FollowingInbox';
import { followKey, followTheme, unfollowTheme } from './followStore';
import { renderWithProviders } from '../../../test/renderWithProviders';

const economicApi = vi.hoisted(() => ({
  getEconomicThemeHistory: vi.fn(),
  getEconomicThemeBriefing: vi.fn(),
}));
vi.mock('../../../api/economicThemes', () => economicApi);
const session = vi.hoisted(() => ({ recordThemeEvent: vi.fn(() => true) }));
vi.mock('../measurement/themeSession', async (importOriginal) => ({
  ...(await importOriginal()),
  recordThemeEvent: session.recordThemeEvent,
}));

const GEN = '30000000-0000-4000-8000-000000000002';
const AT = '2026-12-11T14:30:00+00:00';
const theme = (index) => `20000000-0000-4000-8000-${String(index).padStart(12, '0')}`;
const MEMORY = theme(1);
const TENCENT = theme(2);
const catalog = {
  generation_id: GEN,
  published_at: AT,
  market: 'US',
  themes: Array.from({ length: 60 }, (_, index) => ({ economic_theme_id: theme(index), display_name: `Theme ${index}` })),
  redirects: [],
};
const item = (themeId, type, ref, extra = {}) => ({
  item_id: `${themeId}|US|2026-12-11|${type}|${ref}`,
  item_type: type,
  item_ref_id: String(ref),
  economic_theme_id: themeId,
  published_economic_theme_id: themeId,
  display_name: `Theme ${Number(themeId.slice(-4))}`,
  market: 'US',
  session_date: '2026-12-11',
  generation_id: GEN,
  scan_id: null,
  detail: {},
  ...extra,
});
const evidence = (themeId, ref, extra) => item(themeId, 'material_fact', ref, {
  detail: { summary: `Fact ${ref}`, citations: [], citation_reason: 'citation_unavailable', ...extra },
});
const briefing = (market, items, extra = {}) => ({
  market,
  days: 7,
  redirects: [],
  market_data: { is_stale: false },
  sessions: [{ session_date: '2026-12-11', items, suppressed: [] }],
  ...extra,
});
const usBriefing = briefing('US', [
  evidence(MEMORY, 1, {
    summary: 'Capacity doubled',
    citations: [
      { source_id: 's1', quote: 'Fabs added', url: 'https://example.com/a', url_reason: null },
      { source_id: 's2', quote: 'Mirror', url: null, url_reason: 'unsafe_url' },
    ],
    citation_reason: null,
  }),
  item(MEMORY, 'adverse_evidence', 2, {
    detail: { summary: 'Order cancelled', adverse_reason: 'status_cancelled', citations: [], citation_reason: 'citation_unavailable' },
  }),
  ...Array.from({ length: 60 }, (_, index) => evidence(theme(index + 3), index + 10)),
]);

const follow = (themeId, market = 'US') => followTheme({
  themeId, market, name: `Theme ${Number(themeId.slice(-4))}`, generationId: GEN, publishedAt: AT,
});

function renderInbox() {
  return renderWithProviders(
    <MemoryRouter initialEntries={['/themes']}>
      <FollowingInbox catalog={catalog} />
    </MemoryRouter>,
  );
}

async function openBriefing() {
  fireEvent.click(screen.getByRole('button', { name: /^Following/ }));
  fireEvent.click(await screen.findByRole('tab', { name: 'Daily briefing' }));
}

describe('DailyBriefing', () => {
  beforeEach(() => {
    localStorage.clear();
    session.recordThemeEvent.mockClear();
    economicApi.getEconomicThemeHistory.mockReset();
    economicApi.getEconomicThemeBriefing.mockReset();
    economicApi.getEconomicThemeBriefing.mockImplementation(async ({ market }) => (
      market === 'US' ? usBriefing : briefing('HK', [])
    ));
  });

  it('reads one batch for 50 follows, keeps only followed themes and records briefing_open', async () => {
    for (let index = 1; index <= 50; index += 1) follow(theme(index));
    renderInbox();
    await openBriefing();

    const day = await screen.findByRole('region', { name: 'Fri, Dec 11 · US' });
    expect(economicApi.getEconomicThemeBriefing).toHaveBeenCalledTimes(1);
    expect(economicApi.getEconomicThemeBriefing).toHaveBeenCalledWith({ market: 'US' });
    expect(economicApi.getEconomicThemeHistory).not.toHaveBeenCalled();
    expect(session.recordThemeEvent).toHaveBeenCalledWith('briefing_open', 'overview', {
      generationId: GEN, eligibleCount: 50,
    });
    // Themes 1..50 are followed: MEMORY's two items plus 48 of the 60 others.
    expect(within(day).getAllByRole('listitem').filter((row) => row.dataset.item)).toHaveLength(50);
    expect(within(day).queryByText('Fact 59')).toBeNull();

    const [first] = within(day).getAllByRole('link', { name: 'Theme 1' });
    expect(first).toHaveAttribute('href', `/themes/${MEMORY}?generation=${GEN}&section=evidence`);
    expect(within(day).getByText('Capacity doubled')).toBeInTheDocument();
    expect(within(day).getByRole('link', { name: 'example.com' })).toHaveAttribute('href', 'https://example.com/a');
    expect(within(day).getByText('Unverified source, no safe link')).toBeInTheDocument();
    expect(within(day).getByText('Adverse evidence')).toBeInTheDocument();
    expect(within(day).getAllByText('No citation published').length).toBeGreaterThan(0);
  });

  it('records briefing_open again when the drawer reopens on the briefing', async () => {
    follow(MEMORY);
    renderInbox();
    await openBriefing();
    expect(await screen.findByText('Capacity doubled')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    fireEvent.click(screen.getByRole('button', { name: /^Following/ }));

    expect(await screen.findByText('Capacity doubled')).toBeInTheDocument();
    expect(session.recordThemeEvent.mock.calls.filter(([name]) => name === 'briefing_open')).toHaveLength(2);
  });

  it('reads each followed market once and keeps HK symbols as published', async () => {
    follow(MEMORY);
    follow(TENCENT, 'HK');
    economicApi.getEconomicThemeBriefing.mockImplementation(async ({ market }) => (
      market === 'US'
        ? usBriefing
        : briefing('HK', [item(TENCENT, 'stage2_entry', 700, {
          market: 'HK',
          scan_id: 'scan-hk',
          detail: { security_id: 700, canonical_symbol: '0700.HK', previous_stage: 1, stage: 2 },
        })])
    ));
    renderInbox();
    await openBriefing();

    const hk = await screen.findByRole('region', { name: 'Fri, Dec 11 · HK' });
    expect(within(hk).getByText('0700.HK entered Stage 2 (was Stage 1)')).toBeInTheDocument();
    expect(within(hk).getByRole('link', { name: 'Theme 2' }))
      .toHaveAttribute('href', `/themes/${TENCENT}?generation=${GEN}&section=companies`);
    expect(economicApi.getEconomicThemeBriefing.mock.calls.map(([params]) => params.market).sort()).toEqual(['HK', 'US']);
  });

  it('drops a theme the moment it is unfollowed', async () => {
    follow(MEMORY);
    follow(theme(3));
    renderInbox();
    await openBriefing();

    expect(await screen.findByText('Capacity doubled')).toBeInTheDocument();
    act(() => unfollowTheme(followKey(MEMORY, 'US')));

    expect(screen.queryByText('Capacity doubled')).toBeNull();
    expect(screen.getByText('Fact 10')).toBeInTheDocument();
  });

  it('invites a first follow and says when followed themes are quiet', async () => {
    renderInbox();
    await openBriefing();
    expect(screen.getByText('Follow a theme to see its daily briefing here.')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeBriefing).not.toHaveBeenCalled();

    act(() => follow(theme(59), 'HK'));
    expect(await screen.findByText('No changes for the themes you follow in the last 7 sessions.')).toBeInTheDocument();
  });

  it('warns when degraded_reasons indicate missing history or unresolved developments', async () => {
    follow(MEMORY);
    economicApi.getEconomicThemeBriefing.mockResolvedValue({
      ...briefing('US', []),
      degraded_reasons: ['history_gap', 'development_unavailable'],
    });
    renderInbox();
    await openBriefing();

    expect(await screen.findByText(/Some publications in this window are missing from history/)).toBeInTheDocument();
    expect(screen.getByText(/Some development records could not be resolved/)).toBeInTheDocument();
  });

  it('keeps loaded market briefings visible when another market fails and retries only the failed market', async () => {
    follow(MEMORY, 'US');
    follow(TENCENT, 'HK');
    let failHk = true;
    economicApi.getEconomicThemeBriefing.mockImplementation(async ({ market }) => {
      if (market === 'US') return usBriefing;
      if (failHk) throw Object.assign(new Error('boom'), { response: { status: 503 } });
      return briefing('HK', [item(TENCENT, 'stage2_entry', 700, {
        market: 'HK',
        scan_id: 'scan-hk',
        detail: { security_id: 700, canonical_symbol: '0700.HK', previous_stage: 1, stage: 2 },
      })]);
    });
    renderInbox();
    await openBriefing();

    expect(await screen.findByText('Capacity doubled')).toBeInTheDocument();
    expect(screen.getByText('Could not load the HK daily briefing.')).toBeInTheDocument();

    failHk = false;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByText('0700.HK entered Stage 2 (was Stage 1)')).toBeInTheDocument();
    expect(screen.queryByText('Could not load the HK daily briefing.')).toBeNull();
  });

  it('scopes the empty message to loaded markets when another market fails, and handles follows with no market', async () => {
    follow(MEMORY, 'US');
    follow(TENCENT, 'HK');
    economicApi.getEconomicThemeBriefing.mockImplementation(async ({ market }) => {
      if (market === 'US') return briefing('US', []);
      throw Object.assign(new Error('boom'), { response: { status: 503 } });
    });
    renderInbox();
    await openBriefing();

    expect(await screen.findByText('Could not load the HK daily briefing.')).toBeInTheDocument();
    expect(screen.getByText('No changes in US in the last 7 sessions.')).toBeInTheDocument();
  });

  it('asks to select a market instead of spinning forever when follows have no resolved market', async () => {
    follow(MEMORY, null);
    renderWithProviders(
      <MemoryRouter>
        <FollowingInbox catalog={{ ...catalog, market: null }} />
      </MemoryRouter>,
    );
    await openBriefing();

    expect(screen.getByText('Select a market to load the daily briefing for these follows.')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeBriefing).not.toHaveBeenCalled();
  });

  it('warns about stale market data, then retries a failed read', async () => {
    follow(MEMORY);
    let fail = true;
    economicApi.getEconomicThemeBriefing.mockImplementation(async () => {
      if (fail) throw Object.assign(new Error('boom'), { response: { status: 503 } });
      return {
        ...usBriefing,
        market_data: { is_stale: true, scan_id: 'scan-1', scan_as_of_date: '2026-12-09', missed_sessions: 2 },
      };
    });
    renderInbox();
    await openBriefing();

    expect(screen.getByText('Loading briefing…')).toBeInTheDocument();
    expect(await screen.findByText('Could not load the daily briefing.')).toBeInTheDocument();
    fail = false;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByText('US market data is stale: the latest scan is from Wed, Dec 9, 2 sessions behind.'))
      .toBeInTheDocument();
    expect(screen.getByText('Capacity doubled')).toBeInTheDocument();
  });
});
