import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { act, fireEvent, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import RelationshipsSection from '../research/RelationshipsSection';
import { renderWithProviders } from '../../../test/renderWithProviders';

const api = vi.hoisted(() => ({ getEconomicThemeResearchDetail: vi.fn() }));
vi.mock('../../../api/economicThemes', () => api);

const GEN = 'gen-1';
const CYCLE = 'Cycle (already in path)';

const edge = (id, target, name, fields = {}) => ({
  relationship_id: id,
  kind: 'specialization',
  direction: 'narrower_to_broader',
  discriminator: '',
  role: 'source',
  related_theme_id: target,
  related_canonical_theme_id: target,
  related_display_name: name,
  related_status: 'live',
  ...fields,
});
const themeOf = (id, relationships = [], exposures = []) => ({
  economic_theme_id: id, display_name: id, relationships, exposures,
});
const detailOf = (theme) => ({ generation_id: GEN, economic_theme_id: theme.economic_theme_id, theme });
const serve = (graph) => api.getEconomicThemeResearchDetail.mockImplementation(async (id, { generationId }) => {
  if (generationId !== GEN || !graph[id]) throw new Error(`unexpected read ${id} ${generationId}`);
  return detailOf(graph[id]);
});
const callsFor = (id) => api.getEconomicThemeResearchDetail.mock.calls.filter(([themeId]) => themeId === id);

function Probe() {
  const { pathname, search, state } = useLocation();
  return <p data-testid="location">{`${pathname}${search} from ${state?.fromLabel}`}</p>;
}

function renderExplorer(root, { onOpen = vi.fn(), queryClient } = {}) {
  return renderWithProviders(
    <MemoryRouter initialEntries={['/themes/A']}>
      <Routes>
        <Route
          path="/themes/:themeId"
          element={(
            <>
              <RelationshipsSection
                theme={root}
                generationId={GEN}
                linkState={{ from: '/themes', fromLabel: 'Economic Themes' }}
                onOpenRelationship={onOpen}
              />
              <Probe />
            </>
          )}
        />
      </Routes>
    </MemoryRouter>,
    queryClient ? { queryClient } : undefined,
  );
}

const toggle = (name, scope = screen) => scope.getByRole('button', { name: `Related themes of ${name}` });
const childrenOf = (name) => screen.findByRole('list', { name: `Themes related to ${name}` });

describe('RelationshipExplorer', () => {
  beforeEach(() => {
    api.getEconomicThemeResearchDetail.mockReset();
  });

  it('renders the first hop from the detail payload without a request', () => {
    renderExplorer(themeOf('A', [
      edge('a-b', 'B', 'Semiconductors'),
      edge('a-c', 'C', 'Memory', { kind: 'distinct', direction: 'symmetric', discriminator: 'contrast' }),
      edge('d-a', 'D', 'AI Memory', { role: 'target' }),
    ]));

    const list = within(screen.getByRole('list', { name: 'Related themes' }));
    expect(list.getAllByRole('listitem')).toHaveLength(3);
    expect(list.getByRole('link', { name: 'Semiconductors' })).toHaveAttribute('href', `/themes/B?generation=${GEN}`);
    expect(list.getAllByText('Specialization')).toHaveLength(2);
    expect(list.getByText('Broader theme')).toBeInTheDocument();
    expect(list.getByText('Narrower theme')).toBeInTheDocument();
    expect(list.getByText('Distinct')).toBeInTheDocument();
    expect(list.getByText('Two-way')).toBeInTheDocument();
    expect(toggle('Semiconductors')).toHaveAttribute('aria-expanded', 'false');
    expect(api.getEconomicThemeResearchDetail).not.toHaveBeenCalled();
  });

  it('says when relationships are missing or empty', () => {
    const { unmount } = renderExplorer({ economic_theme_id: 'A', relationships: null });
    expect(screen.getByText('Relationships were not published for this theme.')).toBeInTheDocument();
    unmount();
    renderExplorer(themeOf('A'));
    expect(screen.getByText('No related themes published.')).toBeInTheDocument();
  });

  it('loads a hop on expand from the pinned publication, collapses it, and reopens it from cache', async () => {
    serve({ B: themeOf('B', [edge('b-d', 'D', 'Data centers')]) });
    renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors')]));

    fireEvent.click(toggle('Semiconductors'));
    expect(toggle('Semiconductors')).toHaveAttribute('aria-expanded', 'true');
    expect(screen.getByRole('status')).toHaveTextContent('Loading related themes');
    expect(within(await childrenOf('Semiconductors')).getByRole('link', { name: 'Data centers' }))
      .toHaveAttribute('href', `/themes/D?generation=${GEN}`);
    expect(api.getEconomicThemeResearchDetail).toHaveBeenCalledWith('B', { generationId: GEN });

    fireEvent.click(toggle('Semiconductors'));
    expect(toggle('Semiconductors')).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('link', { name: 'Data centers' })).not.toBeInTheDocument();

    fireEvent.click(toggle('Semiconductors'));
    expect(screen.getByRole('link', { name: 'Data centers' })).toBeInTheDocument();
    expect(api.getEconomicThemeResearchDetail).toHaveBeenCalledTimes(1);
  });

  it('opens a theme from any depth with the back state and an open event', async () => {
    const onOpen = vi.fn();
    serve({ B: themeOf('B', [edge('b-d', 'D', 'Data centers')]) });
    renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors')]), { onOpen });

    fireEvent.click(toggle('Semiconductors'));
    fireEvent.click(within(await childrenOf('Semiconductors')).getByRole('link', { name: 'Data centers' }));

    expect(onOpen).toHaveBeenCalledWith('D');
    expect(screen.getByTestId('location')).toHaveTextContent(`/themes/D?generation=${GEN} from Economic Themes`);
  });

  it('expands a shared child under both paths of a diamond', async () => {
    serve({
      B: themeOf('B', [edge('b-d', 'D', 'Data centers')]),
      C: themeOf('C', [edge('c-d', 'D', 'Data centers')]),
      D: themeOf('D', [edge('d-e', 'E', 'Power')]),
    });
    renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors'), edge('a-c', 'C', 'Memory')]));

    fireEvent.click(toggle('Semiconductors'));
    fireEvent.click(toggle('Memory'));
    for (const parent of ['Semiconductors', 'Memory']) {
      const list = within(await childrenOf(parent));
      expect(list.queryByText(CYCLE)).not.toBeInTheDocument();
      fireEvent.click(toggle('Data centers', list));
    }

    await waitFor(() => {
      const lists = screen.getAllByRole('list', { name: 'Themes related to Data centers' });
      expect(lists.map((list) => within(list).getByRole('link', { name: 'Power' }))).toHaveLength(2);
    });
    expect(callsFor('D')).toHaveLength(1);
  });

  it('stops a cycle back to an ancestor with a badge instead of an expander', async () => {
    serve({
      B: themeOf('B', [
        edge('a-b', 'A', 'AI Memory', { role: 'target' }),
        edge('b-c', 'C', 'Memory'),
      ]),
      C: themeOf('C', [edge('c-b', 'B', 'Semiconductors', { role: 'target' })]),
    });
    renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors')]));

    fireEvent.click(toggle('Semiconductors'));
    const fromB = within(await childrenOf('Semiconductors'));
    const backToA = fromB.getByRole('link', { name: 'AI Memory' }).closest('li');
    expect(within(backToA).getByText(CYCLE)).toBeInTheDocument();
    expect(within(backToA).queryByRole('button')).not.toBeInTheDocument();

    fireEvent.click(toggle('Memory', fromB));
    const fromC = within(await childrenOf('Memory'));
    expect(within(fromC.getByRole('link', { name: 'Semiconductors' }).closest('li')).getByText(CYCLE))
      .toBeInTheDocument();
    expect(fromC.queryByRole('button')).not.toBeInTheDocument();
  });

  it('treats a self-edge as a cycle at the first hop', () => {
    renderExplorer(themeOf('A', [edge('a-a', 'A', 'AI Memory')]));

    expect(screen.getByRole('link', { name: 'AI Memory' })).toBeInTheDocument();
    expect(screen.getByText(CYCLE)).toBeInTheDocument();
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });

  it('links and expands a merged target by its canonical theme', async () => {
    serve({ B: themeOf('B') });
    renderExplorer(themeOf('A', [
      edge('a-old', 'OLD', 'Semiconductors', { related_canonical_theme_id: 'B', related_status: 'merged' }),
    ]));

    expect(screen.getByRole('link', { name: 'Semiconductors' })).toHaveAttribute('href', `/themes/B?generation=${GEN}`);
    expect(screen.getByText('(merged)')).toBeInTheDocument();
    fireEvent.click(toggle('Semiconductors'));
    expect(await screen.findByText('No related themes published.')).toBeInTheDocument();
    expect(api.getEconomicThemeResearchDetail).toHaveBeenCalledWith('B', { generationId: GEN });
  });

  it('shows a retired or unresolved target as unavailable and not expandable', () => {
    renderExplorer(themeOf('A', [
      edge('a-x', 'X', null, { related_canonical_theme_id: null, related_status: 'unavailable', kind: 'distinct' }),
    ]));

    expect(screen.getByText('Retired or unavailable theme')).toBeInTheDocument();
    expect(screen.queryByRole('link')).not.toBeInTheDocument();
    expect(screen.queryByRole('button')).not.toBeInTheDocument();
  });

  it('keeps shared company exposure apart from the stated link and invents no direction', async () => {
    const security = (id, symbol) => ({ security_id: id, canonical_symbol: symbol, market: 'US', exposures: [] });
    const unresolved = { security_id: null, canonical_symbol: null, market: null, exposures: [] };
    serve({ B: themeOf('B', [], [security(1, 'MU'), security(3, 'AMD'), unresolved]) });
    renderExplorer(themeOf(
      'A',
      [edge('a-b', 'B', 'Semiconductors', { kind: 'distinct', direction: null })],
      [security(1, 'MU'), security(2, 'NVDA'), unresolved],
    ));

    expect(screen.getByText('Distinct')).toBeInTheDocument();
    expect(screen.queryByText(/Broader theme|Narrower theme|Two-way/)).not.toBeInTheDocument();
    fireEvent.click(toggle('Semiconductors'));
    expect(await screen.findByText('Shared companies (exposure overlap, not a stated link): MU')).toBeInTheDocument();
  });

  it('retries a failed hop without touching its siblings', async () => {
    let down = true;
    api.getEconomicThemeResearchDetail.mockImplementation(async (id) => {
      if (down) {
        down = false;
        throw new Error('Network Error');
      }
      return detailOf(themeOf(id, [edge('b-d', 'D', 'Data centers')]));
    });
    renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors'), edge('a-c', 'C', 'Memory')]));

    fireEvent.click(toggle('Semiconductors'));
    expect(await screen.findByText('Could not load related themes.')).toBeInTheDocument();
    expect(toggle('Memory')).toHaveAttribute('aria-expanded', 'false');
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }));

    expect(within(await childrenOf('Semiconductors')).getByRole('link', { name: 'Data centers' })).toBeInTheDocument();
    expect(screen.queryByText('Could not load related themes.')).not.toBeInTheDocument();
    expect(callsFor('B')).toHaveLength(2);
  });

  it('expands and collapses from the keyboard', async () => {
    const user = userEvent.setup();
    serve({ B: themeOf('B', [edge('b-d', 'D', 'Data centers')]) });
    renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors')]));

    await user.tab();
    expect(toggle('Semiconductors')).toHaveFocus();
    await user.keyboard('{Enter}');
    expect(await screen.findByRole('link', { name: 'Data centers' })).toBeInTheDocument();
    expect(toggle('Semiconductors')).toHaveFocus();
    await user.keyboard(' ');
    expect(toggle('Semiconductors')).toHaveAttribute('aria-expanded', 'false');
    expect(screen.queryByRole('link', { name: 'Data centers' })).not.toBeInTheDocument();
  });

  it('renders 100 cached edges on expand in one pass without a request', () => {
    const wide = Array.from({ length: 100 }, (_, index) => edge(`b-${index}`, `T${index}`, `Theme ${index}`));
    const view = renderExplorer(themeOf('A', [edge('a-b', 'B', 'Semiconductors')]));
    view.queryClient.setQueryData(['economicThemeResearchDetail', 'B', GEN], detailOf(themeOf('B', wide)));

    act(() => { fireEvent.click(toggle('Semiconductors')); });

    expect(within(screen.getByRole('list', { name: 'Themes related to Semiconductors' })).getAllByRole('link'))
      .toHaveLength(100);
    expect(screen.queryByRole('status')).not.toBeInTheDocument();
    expect(api.getEconomicThemeResearchDetail).not.toHaveBeenCalled();
  });
});
