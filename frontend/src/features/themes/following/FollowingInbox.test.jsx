import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import FollowingInbox from './FollowingInbox';
import { FOLLOW_STORE_KEY, followTheme } from './followStore';
import { renderWithProviders } from '../../../test/renderWithProviders';

const economicApi = vi.hoisted(() => ({ getEconomicThemeHistory: vi.fn() }));
vi.mock('../../../api/economicThemes', () => economicApi);

const GEN_1 = '30000000-0000-4000-8000-000000000001';
const GEN_2 = '30000000-0000-4000-8000-000000000002';
const MEMORY = '20000000-0000-4000-8000-000000000001';
const SEMIS = '20000000-0000-4000-8000-000000000002';
const OLD = '20000000-0000-4000-8000-000000000003';
const AT_1 = '2026-12-10T14:30:00+00:00';
const AT_2 = '2026-12-11T14:30:00+00:00';

const catalog = {
  generation_id: GEN_2,
  published_at: AT_2,
  generation: { authority_mode: 'economic' },
  themes: [
    { economic_theme_id: MEMORY, display_name: 'AI Memory' },
    { economic_theme_id: SEMIS, display_name: 'Semiconductors' },
  ],
  redirects: [],
};
const observation = (themeId, rank) => ({
  economic_theme_id: themeId,
  lifecycle: 'established',
  rankings: { broad_confirmation: { rank } },
  members: [],
  source_refs: { source_family_ids: [], development_observation_ids: [], signal_ids: [] },
});
const generation = (generationId, publishedAt, observations, size) => ({
  generation_id: generationId,
  published_at: publishedAt,
  metrics_formula_version: 'v3',
  ranking_cohorts: { broad_confirmation: { status: 'known', size } },
  observations,
});
const memoryHistory = {
  canonical_economic_theme_id: MEMORY,
  generations: [
    generation(GEN_1, AT_1, [observation(MEMORY, 12)], 38),
    generation(GEN_2, AT_2, [observation(MEMORY, 8)], 40),
  ],
  gaps: [],
};
const notFound = Object.assign(new Error('not found'), { response: { status: 404 } });

function LocationProbe() {
  const location = useLocation();
  return <output data-testid="location">{location.pathname}</output>;
}

function renderInbox() {
  return renderWithProviders(
    <MemoryRouter initialEntries={['/themes']}>
      <Routes>
        <Route path="/themes" element={<FollowingInbox catalog={catalog} />} />
        <Route path="/themes/:themeId" element={<LocationProbe />} />
      </Routes>
    </MemoryRouter>,
  );
}

const follow = (themeId, name, generationId = GEN_1, publishedAt = AT_1) => followTheme({
  themeId, market: 'US', name, generationId, publishedAt,
});
const openInbox = async () => {
  fireEvent.click(screen.getByRole('button', { name: /^Following/ }));
  return screen.findByRole('list', { name: 'Followed themes' });
};
const items = (list) => within(list).getAllByRole('listitem');
const stored = () => JSON.parse(localStorage.getItem(FOLLOW_STORE_KEY)).follows;

describe('FollowingInbox', () => {
  beforeEach(() => {
    localStorage.clear();
    economicApi.getEconomicThemeHistory.mockReset();
    economicApi.getEconomicThemeHistory.mockImplementation(async (themeId) => {
      if (themeId === MEMORY) return memoryHistory;
      throw notFound;
    });
  });

  it('states that follows stay on this device and invites a first follow', async () => {
    renderInbox();

    fireEvent.click(screen.getByRole('button', { name: 'Following' }));

    expect(await screen.findByRole('heading', { name: 'Following' })).toBeInTheDocument();
    expect(screen.getByText(/Saved on this device/)).toBeInTheDocument();
    expect(screen.getByText('Follow a theme to see what changes in each new publication.')).toBeInTheDocument();
  });

  it('counts updated follows and reads history only for them, labelling each state in words', async () => {
    follow(MEMORY, 'AI Memory');
    follow(SEMIS, 'Semiconductors', GEN_2, AT_2);
    follow(OLD, 'HBM Memory');
    renderInbox();

    expect(screen.getByRole('button', { name: 'Following · 2 updated' })).toBeInTheDocument();
    const list = await openInbox();

    const [memory, old, semis] = items(list);
    expect(within(memory).getByRole('link', { name: 'AI Memory' })).toHaveAttribute('href', `/themes/${MEMORY}`);
    expect(within(memory).getByText('Updated')).toBeInTheDocument();
    expect(await within(memory).findByText('Confirmed rank #12 of 38 → #8 of 40')).toBeInTheDocument();
    expect(within(old).getByText('Retired')).toBeInTheDocument();
    expect(within(old).getByText(/No longer in the current publication/)).toBeInTheDocument();
    expect(within(old).getByRole('link', { name: 'HBM Memory' }))
      .toHaveAttribute('href', `/themes/${OLD}?generation=${GEN_1}`);
    expect(await within(old).findByText('No history recorded for this theme yet.')).toBeInTheDocument();
    expect(within(semis).getByText('Up to date')).toBeInTheDocument();
    expect(within(semis).queryByRole('button', { name: /Mark read/ })).toBeNull();
    expect(economicApi.getEconomicThemeHistory.mock.calls.map(([themeId]) => themeId).sort()).toEqual([MEMORY, OLD]);
  });

  it('marks one follow read, then all, and keeps them read', async () => {
    follow(MEMORY, 'AI Memory');
    follow(OLD, 'HBM Memory');
    renderInbox();
    await openInbox();

    expect(screen.getByText('2 updated since you last looked')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Mark read, AI Memory' }));

    expect(await screen.findByText('1 updated since you last looked')).toBeInTheDocument();
    expect(stored().find((row) => row.themeId === MEMORY)).toEqual(expect.objectContaining({
      lastSeenGenerationId: GEN_2, lastSeenPublishedAt: AT_2,
    }));

    fireEvent.click(screen.getByRole('button', { name: 'Mark all read' }));

    expect(await screen.findByText('All caught up')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Mark all read' })).toBeDisabled();
    expect(stored().find((row) => row.themeId === OLD)).toEqual(expect.objectContaining({
      lastSeenGenerationId: GEN_1, retiredSeen: true,
    }));
  });

  it('unfollows a theme and opens another from the inbox', async () => {
    follow(MEMORY, 'AI Memory');
    follow(SEMIS, 'Semiconductors');
    renderInbox();
    await openInbox();

    fireEvent.click(screen.getByRole('button', { name: 'Unfollow, Semiconductors' }));

    expect(screen.queryByRole('link', { name: 'Semiconductors' })).toBeNull();
    expect(stored().map((row) => row.themeId)).toEqual([MEMORY]);

    fireEvent.click(screen.getByRole('link', { name: 'AI Memory' }));
    expect(screen.getByTestId('location')).toHaveTextContent(`/themes/${MEMORY}`);
  });

  it('shows loading, then a retryable error for a failed change read', async () => {
    follow(MEMORY, 'AI Memory');
    let fail = true;
    economicApi.getEconomicThemeHistory.mockImplementation(async () => {
      if (fail) throw Object.assign(new Error('boom'), { response: { status: 500 } });
      return memoryHistory;
    });
    renderInbox();
    await openInbox();

    expect(screen.getByText('Loading changes…')).toBeInTheDocument();
    expect(await screen.findByText('Could not load changes.')).toBeInTheDocument();
    fail = false;
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));

    expect(await screen.findByText('Confirmed rank #12 of 38 → #8 of 40')).toBeInTheDocument();
  });

  it('says when a publication brought no tracked change', async () => {
    follow(MEMORY, 'AI Memory');
    economicApi.getEconomicThemeHistory.mockResolvedValue({
      ...memoryHistory,
      generations: [
        generation(GEN_1, AT_1, [observation(MEMORY, 8)], 40),
        generation(GEN_2, AT_2, [observation(MEMORY, 8)], 40),
      ],
    });
    renderInbox();
    await openInbox();

    expect(await screen.findByText('No tracked changes since you last looked.')).toBeInTheDocument();
  });

  it('moves a follow onto the theme history says it merged into, with a merged-from note', async () => {
    follow(OLD, 'HBM Memory');
    economicApi.getEconomicThemeHistory.mockResolvedValue(memoryHistory);
    renderInbox();
    const list = await openInbox();

    expect(await within(list).findByText('Merged from HBM Memory')).toBeInTheDocument();
    expect(within(list).getByRole('link', { name: 'AI Memory' })).toHaveAttribute('href', `/themes/${MEMORY}`);
    expect(items(list)).toHaveLength(1);
    expect(stored()).toEqual([expect.objectContaining({ themeId: MEMORY, lastSeenGenerationId: GEN_1 })]);
  });

  it('warns when this browser is not saving follows', async () => {
    localStorage.setItem(FOLLOW_STORE_KEY, JSON.stringify({ version: 99, follows: [] }));
    renderInbox();

    fireEvent.click(screen.getByRole('button', { name: 'Following' }));

    expect(await screen.findByText(/This browser is not saving follows/)).toBeInTheDocument();
  });

  it('follows next_cursor across capped history pages until the current publication is reached', async () => {
    follow(MEMORY, 'AI Memory');
    const asOf = '2026-12-16T10:00:00+00:00';
    economicApi.getEconomicThemeHistory.mockImplementation(async (_themeId, params) => {
      if (!params?.cursor) {
        return {
          canonical_economic_theme_id: MEMORY,
          as_of: asOf,
          days: params?.days,
          generations: [generation(GEN_1, AT_1, [observation(MEMORY, 12)], 38)],
          gaps: [{ start: AT_1, end: AT_2, reason: 'generation_not_captured' }],
          has_more: true,
          next_cursor: 'page-2',
        };
      }
      return {
        canonical_economic_theme_id: MEMORY,
        as_of: asOf,
        days: params?.days,
        generations: [generation(GEN_2, AT_2, [observation(MEMORY, 8)], 40)],
        gaps: [],
        has_more: false,
        next_cursor: null,
      };
    });
    renderInbox();
    const list = await openInbox();

    expect(await within(list).findByText('Confirmed rank #12 of 38 → #8 of 40')).toBeInTheDocument();
    expect(within(list).getByText(/Some publications since you last looked are missing from history/)).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledTimes(2);
    expect(economicApi.getEconomicThemeHistory.mock.calls[1][1]).toEqual(
      expect.objectContaining({ asOf, cursor: 'page-2' }),
    );
  });

  it('refetches when reopening after a missing current or baseline generation, then caches once complete', async () => {
    follow(MEMORY, 'AI Memory');
    let stage = 'missing-current';
    economicApi.getEconomicThemeHistory.mockImplementation(async () => {
      if (stage === 'missing-current') {
        return { ...memoryHistory, generations: [generation(GEN_1, AT_1, [observation(MEMORY, 12)], 38)] };
      }
      if (stage === 'missing-baseline') {
        return { ...memoryHistory, generations: [generation(GEN_2, AT_2, [observation(MEMORY, 8)], 40)] };
      }
      return memoryHistory;
    });
    renderInbox();
    await openInbox();

    expect(await screen.findByText('History has not recorded the current publication yet.')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledTimes(1);

    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Following' })).toBeNull());

    stage = 'missing-baseline';
    await openInbox();
    expect(await screen.findByText('History does not reach back to the publication you last saw.')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledTimes(2);

    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Following' })).toBeNull());

    stage = 'complete';
    await openInbox();
    expect(await screen.findByText('Confirmed rank #12 of 38 → #8 of 40')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledTimes(3);

    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Following' })).toBeNull());

    await openInbox();
    expect(await screen.findByText('Confirmed rank #12 of 38 → #8 of 40')).toBeInTheDocument();
    expect(economicApi.getEconomicThemeHistory).toHaveBeenCalledTimes(3);
  });

  it('links a retired merged follow to its retained baseline theme ID and generation', async () => {
    const RETIRED_TARGET = '20000000-0000-4000-8000-000000000009';
    localStorage.setItem(FOLLOW_STORE_KEY, JSON.stringify({
      version: 1,
      follows: [{
        themeId: RETIRED_TARGET,
        market: 'US',
        name: 'Retired Target',
        lastSeenGenerationId: GEN_1,
        lastSeenPublishedAt: AT_1,
        lastSeenThemeId: OLD,
        mergedFrom: [{ themeId: OLD, name: 'HBM Memory' }],
      }],
    }));
    renderInbox();
    const list = await openInbox();

    expect(within(list).getByRole('link', { name: 'Retired Target' }))
      .toHaveAttribute('href', `/themes/${OLD}?generation=${GEN_1}`);
  });

  it('opens from the keyboard and closes with Escape', async () => {
    const user = userEvent.setup();
    follow(MEMORY, 'AI Memory');
    renderInbox();

    await user.tab();
    expect(screen.getByRole('button', { name: 'Following · 1 updated' })).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(await screen.findByRole('heading', { name: 'Following' })).toBeInTheDocument();
    await user.keyboard('{Escape}');

    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Following' })).toBeNull());
  });
});
