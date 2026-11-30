import { configure, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import {
  allPendingScoreboardFixture,
  liveClosedAtFiveScoreboardFixture,
  nothingPendingScoreboardFixture,
  nullBenchmarkScoreboardFixture,
  pendingArtifactScoreboardFixture,
  preFixOnlyScoreboardFixture,
  scoreboardFixture,
} from '../../test/fixtures/scoreboardFixtures';
import { renderWithProviders } from '../../test/renderWithProviders';
import { getDesignTokens } from '../../theme';
import { StaticMarketProvider } from '../StaticMarketContext';
import StaticLayout from '../StaticLayout';
import StaticScoreboardPage from './StaticScoreboardPage';

// Role queries on this page take about 1000ms on a loaded machine, the default timeout.
configure({ asyncUtilTimeout: 5000 });

const ARTIFACT_TITLE = 'Recovered';
const PRE_FIX_TITLE = 'Recovered, pre-Stage fix';
const ARTIFACT_TOGGLE = `${ARTIFACT_TITLE} Not live`;
const PRE_FIX_TOGGLE = `${PRE_FIX_TITLE} Not live`;
const REPLAY_TITLE = 'Replayed';
const REPLAY_TOGGLE = `${REPLAY_TITLE} Not live`;
const REPLAY_DETAIL = "Reconstructed from stored prices with today's screen code, for days before recording began."
  + ' Stocks that delisted before the replay may be missing.';
const ALL_PENDING = 'No window has closed yet. Nothing here is a result.';
const ALPHA_HELP = "Yearly return beyond what the market's moves explain (CAPM against the benchmark). Bold when significant.";
const ALPHA_RULE = 'Alpha is the yearly return beyond what the daily moves of SPY explain (CAPM, no risk-free rate),'
  + ' holding each pick from the close of its entry day, open windows included. Its pick returns include dividends.'
  + " Most markets' benchmarks are price indices that leave dividends out, which raises alpha there by about beta × the index's dividend yield."
  + ' Bold values are significant at 95%.';
const DARK = getDesignTokens('dark').palette;
const DARK_TEXT = DARK.text;

const manifest = {
  default_market: 'US',
  generation: 'g1',
  data_root: 'g/g1/',
  supported_markets: ['US', 'HK', 'JP', 'AU', 'TW', 'CN', 'DE', 'KR'],
  unavailable_markets: [],
  markets: {
    US: { display_name: 'United States', assets: { scoreboard: { path: 'markets/us/scoreboard.json' } } },
    HK: { display_name: 'Hong Kong', assets: { scoreboard: { path: 'markets/hk/scoreboard.json' } } },
    JP: { display_name: 'Japan', assets: {} },
    AU: { display_name: 'Australia', assets: { scoreboard: { path: 'markets/au/scoreboard.json' } } },
    TW: { display_name: 'Taiwan', assets: { scoreboard: { path: 'markets/tw/scoreboard.json' } } },
    CN: { display_name: 'China', assets: { scoreboard: { path: 'markets/cn/scoreboard.json' } } },
    DE: { display_name: 'Germany', assets: { scoreboard: { path: 'markets/de/scoreboard.json' } } },
    KR: { display_name: 'South Korea', assets: { scoreboard: { path: 'markets/kr/scoreboard.json' } } },
  },
};

const STATIC_FILES = {
  '/static-data/manifest.json': manifest,
  '/static-data/g/g1/markets/us/scoreboard.json': scoreboardFixture,
  '/static-data/g/g1/markets/hk/scoreboard.json': allPendingScoreboardFixture,
  '/static-data/g/g1/markets/au/scoreboard.json': nullBenchmarkScoreboardFixture,
  '/static-data/g/g1/markets/tw/scoreboard.json': preFixOnlyScoreboardFixture,
  '/static-data/g/g1/markets/cn/scoreboard.json': pendingArtifactScoreboardFixture,
  '/static-data/g/g1/markets/de/scoreboard.json': liveClosedAtFiveScoreboardFixture,
  '/static-data/g/g1/markets/kr/scoreboard.json': nothingPendingScoreboardFixture,
};

const respondWith = (body) => (body
  ? { ok: true, status: 200, json: async () => body }
  : { ok: false, status: 500, json: async () => ({}) });

const renderRoute = (entry) => renderWithProviders(
  <MemoryRouter initialEntries={[entry]}>
    <StaticMarketProvider supportedMarkets={manifest.supported_markets} defaultMarket="US">
      <StaticLayout><StaticScoreboardPage /></StaticLayout>
    </StaticMarketProvider>
  </MemoryRouter>,
);

const HEADER_NAMES = ['Screen', 'Sample', 'Median', 'Positive', 'Beat benchmark', 'Median excess', 'Alpha'];
// Each full label must name exactly one header, in column order.
const headerNames = (section) => {
  const headers = within(section).getAllByRole('columnheader');
  return HEADER_NAMES.filter((name, index) => within(section).getByRole('columnheader', { name }) === headers[index]);
};
const rowFor = (section, name) => within(section).getByText(name).closest('tr');
const sectionFor = (title) => screen.getByText(title).closest('section');
const scoreboardFetches = () => fetch.mock.calls.map(([url]) => url).filter((url) => url.includes('scoreboard'));
const sectionToggle = (title) => screen.getByRole('button', { name: title });
const openSection = (title) => {
  const toggle = sectionToggle(title);
  if (toggle.getAttribute('aria-expanded') !== 'true') fireEvent.click(toggle);
};
const pressedHorizon = () => within(screen.getByRole('group', { name: 'Horizon' }))
  .getByRole('button', { pressed: true }).textContent;
const sampleOf = (row) => {
  const cell = within(row).getAllByRole('cell')[1];
  return [cell.firstChild.textContent, cell.querySelector('span')?.textContent ?? ''];
};
const namesIn = (section) => within(section).getAllByRole('row').slice(1)
  .map((row) => within(row).getAllByRole('cell')[0].firstChild.textContent);
const statCell = (row, label) => within(row).getAllByRole('cell')[2 + HEADER_NAMES.slice(2).indexOf(label)];
const switchMarket = async (name) => {
  fireEvent.mouseDown(screen.getByRole('combobox', { name: 'Static market selector' }));
  fireEvent.click(await screen.findByRole('option', { name: new RegExp(name) }));
};

describe('StaticScoreboardPage', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn(async (url) => respondWith(STATIC_FILES[url])));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    window.localStorage.clear();
  });

  it('shows a pending live row with counts, dashes and no percent sign', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');

    const row = rowFor(live, 'Minervini');
    expect(sampleOf(row)).toEqual(['357 pending', 'oldest 2 of 5 sessions']);
    expect(row).not.toHaveTextContent('%');
    expect(within(row).getAllByText('-')).toHaveLength(4);
    expect(row).not.toHaveTextContent('Small sample');
    expect(within(live).getByText(ALL_PENDING)).toBeInTheDocument();
  });

  it('says a zero-match cohort has no picks rather than a pending result', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');

    const row = rowFor(live, 'High Tight Flag');
    expect(sampleOf(row)).toEqual(['No picks', '']);
    expect(row).not.toHaveTextContent('pending');
    expect(row).not.toHaveTextContent('%');
  });

  it('keeps the rows of a collapsed section hidden until it is opened', async () => {
    renderRoute('/scoreboard');
    const toggle = await screen.findByRole('button', { name: PRE_FIX_TOGGLE });
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP')).not.toBeVisible();

    openSection(PRE_FIX_TOGGLE);

    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP')).toBeVisible();
  });

  it('changes the shown number when the horizon changes', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);
    const section = sectionFor(PRE_FIX_TITLE);

    expect(sampleOf(rowFor(section, 'VCP'))).toEqual(['540 closed · 13 dates', 'effective 9.0 · 0 pending · 80 overlapping']);
    expect(rowFor(section, 'VCP')).toHaveTextContent('+0.5%');

    fireEvent.click(screen.getByRole('button', { name: '20 sessions' }));

    expect(sampleOf(rowFor(section, 'VCP'))).toEqual(['26 closed · 6 dates', 'effective 4.8 · 300 pending · 294 overlapping']);
    expect(rowFor(section, 'VCP')).toHaveTextContent('-2.3%');
    expect(rowFor(section, 'VCP')).not.toHaveTextContent('+0.5%');
  });

  it('renders the sample cell and the median, positive, beat and excess numbers at 5 sessions', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(ARTIFACT_TOGGLE);

    const row = rowFor(sectionFor(ARTIFACT_TITLE), 'Minervini');
    expect(sampleOf(row))
      .toEqual(['1,298 closed · 12 dates', 'effective 8.4 · 40 pending · 3 no price · 100 overlapping · excess on 1,250']);
    expect(within(row).getAllByRole('cell').slice(2).map((cell) => cell.textContent))
      .toEqual(['+0.9%', '57%', '48%', '+0.1%', '+18.2%']);
    expect(row).not.toHaveTextContent('Small sample');
  });

  it('has Median, Positive, Beat benchmark and Median excess columns and no average', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(headerNames(live)).toEqual(HEADER_NAMES);
    expect(document.body).not.toHaveTextContent(/average/i);
  });

  it('carries short phone labels in the stat headers while their names stay the full labels', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');
    const headers = within(live).getAllByRole('columnheader');

    expect(headerNames(live)).toEqual(HEADER_NAMES);
    expect(headers.slice(2).map((cell) => [...cell.querySelectorAll('[role="button"] > span')].map((span) => span.textContent)))
      .toEqual([['Median', 'Median'], ['Positive', 'Pos.'], ['Beat benchmark', 'Beat'], ['Median excess', 'Excess'], ['Alpha', 'α']]);
  });

  it('keeps the screen name beside the numbers when a narrow table scrolls sideways', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');

    const header = within(live).getByRole('columnheader', { name: 'Screen' });
    const name = within(rowFor(live, 'Minervini')).getAllByRole('cell')[0];
    const sample = within(rowFor(live, 'Minervini')).getAllByRole('cell')[1];
    expect(header).toHaveStyle({ position: 'sticky', left: '0px' });
    expect(name).toHaveStyle({ position: 'sticky', left: '0px' });
    expect(sample).not.toHaveStyle({ position: 'sticky' });
  });

  it('omits the excess count when the benchmark covers every closed window', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);

    expect(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP')).toHaveTextContent('540 closed');
    expect(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP')).not.toHaveTextContent('excess on');
  });

  it('opens the artifact section at 5 sessions when that is the only horizon it has closed', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    expect(sectionToggle(ARTIFACT_TOGGLE)).toHaveAttribute('aria-expanded', 'true');
    expect(sectionToggle(PRE_FIX_TOGGLE)).toHaveAttribute('aria-expanded', 'false');
    expect(pressedHorizon()).toBe('5 sessions');
    const row = rowFor(sectionFor(ARTIFACT_TITLE), 'Minervini');
    expect(row).toBeVisible();
    expect(within(row).getAllByRole('cell').slice(2).map((cell) => cell.textContent))
      .toEqual(['+0.9%', '57%', '48%', '+0.1%', '+18.2%']);
    expect(within(sectionFor(ARTIFACT_TITLE)).queryByText(/Nothing here is a result/)).not.toBeInTheDocument();
  });

  it('opens the pre-fix section of a market with only pre-fix days, at 20 sessions when one closed', async () => {
    renderRoute('/scoreboard?market=TW');
    const toggle = await screen.findByRole('button', { name: PRE_FIX_TOGGLE });

    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(pressedHorizon()).toBe('20 sessions');
    const row = rowFor(sectionFor(PRE_FIX_TITLE), 'VCP');
    expect(row).toBeVisible();
    expect(sampleOf(row)).toEqual(['26 closed · 6 dates', 'effective 4.8 · 300 pending · 294 overlapping']);
  });

  it('passes over an artifact section with nothing closed and opens the pre-fix section at 5 sessions', async () => {
    renderRoute('/scoreboard?market=CN');
    const toggle = await screen.findByRole('button', { name: PRE_FIX_TOGGLE });

    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(sectionToggle(ARTIFACT_TOGGLE)).toHaveAttribute('aria-expanded', 'false');
    expect(pressedHorizon()).toBe('5 sessions');
    expect(sampleOf(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP'))).toEqual(['90 closed · 4 dates', 'effective 3.6 · 0 pending']);
  });

  it('opens nothing and shows 5 sessions when live has closed only at 5', async () => {
    renderRoute('/scoreboard?market=DE');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(sectionToggle(ARTIFACT_TOGGLE)).toHaveAttribute('aria-expanded', 'false');
    expect(sectionToggle(PRE_FIX_TOGGLE)).toHaveAttribute('aria-expanded', 'false');
    expect(pressedHorizon()).toBe('5 sessions');
    expect(sampleOf(rowFor(live, 'Minervini'))).toEqual(['42 closed · 6 dates', 'effective 5.2 · 18 pending']);
    expect(within(live).queryByText(/Nothing here is a result/)).not.toBeInTheDocument();
  });

  it('keeps 20 sessions and the note when every window is pending', async () => {
    renderRoute('/scoreboard?market=HK');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(pressedHorizon()).toBe('20 sessions');
    expect(within(live).getByRole('table', { name: '20-session windows · 2026-11-03 to 2026-11-04' })).toBeInTheDocument();
    expect(within(live).getByText(ALL_PENDING)).toBeInTheDocument();
  });

  it('sums an all-pending section into one line and a bar for its oldest window', async () => {
    renderRoute('/scoreboard?market=HK');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(within(live).getByText('357 picks pending across 1 screen · oldest window 2 of 20 sessions')).toBeInTheDocument();
    const bar = within(live).getByRole('progressbar', { name: 'Oldest window: 2 of 20 sessions' });
    expect(bar).toHaveAttribute('aria-valuenow', '10');
  });

  it('counts pending picks and screens across a section that has closed only at another horizon', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    fireEvent.click(screen.getByRole('button', { name: '20 sessions' }));
    const section = sectionFor(ARTIFACT_TITLE);

    expect(within(section).getByText('1,397 picks pending across 4 screens · oldest window 9 of 20 sessions')).toBeInTheDocument();
    expect(within(section).getByRole('progressbar', { name: 'Oldest window: 9 of 20 sessions' }))
      .toHaveAttribute('aria-valuenow', '45');
  });

  it('folds the per-screen table of an all-pending section into a closed details element', async () => {
    renderRoute('/scoreboard?market=HK');
    const live = (await screen.findByText('Recorded live')).closest('section');

    const details = within(live).getByText('All screens (2)').closest('details');
    expect(details).not.toHaveAttribute('open');
    expect(details).toContainElement(rowFor(live, 'Minervini'));
  });

  it('leaves the table open when nothing is pending, so dropped picks stay in view', async () => {
    renderRoute('/scoreboard?market=KR');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(within(live).getByText(ALL_PENDING)).toBeInTheDocument();
    expect(within(live).queryByText(/picks pending across/)).not.toBeInTheDocument();
    expect(within(live).queryByRole('progressbar')).not.toBeInTheDocument();
    expect(within(live).queryByText(/All screens/)).not.toBeInTheDocument();
    expect(rowFor(live, 'Momentum').closest('details')).toBeNull();
    expect(sampleOf(rowFor(live, 'Momentum'))).toEqual(['No closed windows', '3 no price · 6 overlapping']);
  });

  it('shows no pending strip and an unfolded table once a window has closed', async () => {
    renderRoute('/scoreboard?market=DE');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(rowFor(live, 'Minervini').closest('details')).toBeNull();
    expect(within(live).queryByRole('progressbar')).not.toBeInTheDocument();
    expect(within(live).queryByText(/picks pending across/)).not.toBeInTheDocument();
    expect(within(live).queryByText(/All screens/)).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole('button', { name: '20 sessions' }));
    expect(within(live).getByText('60 picks pending across 1 screen · oldest window 12 of 20 sessions')).toBeInTheDocument();
  });

  it('gives the recovered sections short titles with a Not live badge and the full caveat beneath', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    expect(within(sectionToggle(ARTIFACT_TOGGLE)).getByText('Not live')).toBeVisible();
    expect(within(sectionToggle(ARTIFACT_TOGGLE)).getByText('Recovered from retained build artifacts, not recorded live.'))
      .toBeVisible();
    expect(sectionToggle(PRE_FIX_TOGGLE)).toHaveAttribute('aria-expanded', 'false');
    expect(within(sectionToggle(PRE_FIX_TOGGLE)).getByText('Recovered from retained build artifacts, not recorded live, from before the Stage calculation fix (#671).'))
      .toBeVisible();
    expect(sectionToggle(PRE_FIX_TOGGLE)).toHaveAccessibleDescription(
      'Recovered from retained build artifacts, not recorded live, from before the Stage calculation fix (#671).',
    );
    expect(within(sectionFor('Recorded live')).queryByText('Not live')).not.toBeInTheDocument();
  });

  it('lists replayed cohorts last, collapsed, under a Not live badge that says how their days were made', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    const toggle = sectionToggle(REPLAY_TOGGLE);
    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(toggle).toHaveAccessibleDescription(REPLAY_DETAIL);
    expect(screen.getAllByRole('heading', { level: 2 }).at(-1)).toBe(toggle.closest('h2'));
    openSection(REPLAY_TOGGLE);
    expect(namesIn(sectionFor(REPLAY_TITLE))).toEqual(['Minervini']);
  });

  it('keeps a picked horizon across a market change', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    fireEvent.click(screen.getByRole('button', { name: '60 sessions' }));
    expect(pressedHorizon()).toBe('60 sessions');

    await switchMarket('Taiwan');
    await screen.findByRole('button', { name: PRE_FIX_TOGGLE });

    expect(pressedHorizon()).toBe('60 sessions');
    expect(sampleOf(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP'))).toEqual(['326 pending', 'oldest 22 of 60 sessions · 294 overlapping']);
  });

  it('works out the default again when a market changes, including back to one already loaded', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    expect(pressedHorizon()).toBe('5 sessions');

    await switchMarket('Taiwan');
    const preFix = await screen.findByRole('button', { name: PRE_FIX_TOGGLE });
    expect(preFix).toHaveAttribute('aria-expanded', 'true');
    expect(pressedHorizon()).toBe('20 sessions');

    await switchMarket('United States');
    await screen.findByRole('button', { name: ARTIFACT_TOGGLE });
    expect(pressedHorizon()).toBe('5 sessions');
    expect(sectionToggle(ARTIFACT_TOGGLE)).toHaveAttribute('aria-expanded', 'true');
    expect(sectionToggle(PRE_FIX_TOGGLE)).toHaveAttribute('aria-expanded', 'false');
  });

  it('says Few dates, not Small sample, when many closed windows sit on few dates', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);
    const section = sectionFor(PRE_FIX_TITLE);

    expect(rowFor(section, 'VCP')).not.toHaveTextContent('Few dates');
    fireEvent.click(screen.getByRole('button', { name: '20 sessions' }));
    expect(rowFor(section, 'VCP')).toHaveTextContent('Few dates');
    expect(rowFor(section, 'VCP')).not.toHaveTextContent('Small sample');
  });

  it('names the horizon and the shared date range in the table caption and marks the pressed picker button', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');
    const picker = screen.getByRole('group', { name: 'Horizon' });

    expect(within(live).getByRole('table', { name: '5-session windows · 2026-11-03 to 2026-11-04' })).toBeInTheDocument();
    expect(rowFor(live, 'Minervini')).not.toHaveTextContent('2026-11-03 to 2026-11-04');
    expect(within(picker).getByRole('button', { name: '5 sessions' })).toHaveAttribute('aria-pressed', 'true');

    fireEvent.click(within(picker).getByRole('button', { name: '60 sessions' }));

    expect(within(live).getByRole('table', { name: '60-session windows · 2026-11-03 to 2026-11-04' })).toBeInTheDocument();
    expect(within(picker).getByRole('button', { name: '60 sessions' })).toHaveAttribute('aria-pressed', 'true');
    expect(within(picker).getByRole('button', { name: '5 sessions' })).toHaveAttribute('aria-pressed', 'false');
  });

  it('puts the section heading around the accordion button, not inside it', async () => {
    renderRoute('/scoreboard');
    const toggle = await screen.findByRole('button', { name: ARTIFACT_TOGGLE });

    expect(toggle.closest('h2')).toHaveTextContent(ARTIFACT_TITLE);
    expect(toggle.querySelector('h2')).toBeNull();
    expect(screen.getByRole('heading', { level: 2, name: ARTIFACT_TOGGLE })).toBe(toggle.closest('h2'));
  });

  it.each([
    [ARTIFACT_TOGGLE, 'scoreboard-US-artifact-toggle', 'scoreboard-US-artifact-panel',
      'Recovered Not live Recovered from retained build artifacts, not recorded live.'],
    [PRE_FIX_TOGGLE, 'scoreboard-US-artifact_pre_stage_fix-toggle', 'scoreboard-US-artifact_pre_stage_fix-panel',
      'Recovered, pre-Stage fix Not live Recovered from retained build artifacts, not recorded live, from before the Stage calculation fix (#671).'],
    ['How this is scored', 'scoreboard-method-toggle', 'scoreboard-method-panel', 'How this is scored'],
  ])('connects the toggle and panel of "%s" in both directions', async (title, toggleId, panelId, panelName) => {
    renderRoute('/scoreboard');
    const toggle = await screen.findByRole('button', { name: title });
    openSection(title);
    const panel = screen.getByRole('region', { name: panelName });

    expect(toggle).toHaveAttribute('id', toggleId);
    expect(toggle).toHaveAttribute('aria-controls', panelId);
    expect(panel).toHaveAttribute('id', panelId);
    expect(panel).toHaveAttribute('aria-labelledby', toggleId);
    expect(toggle.closest('h2')).not.toHaveAttribute('id');
    expect(toggle.closest('h2')).not.toHaveAttribute('aria-controls');
  });

  it('takes accordion ids from the selected market', async () => {
    renderRoute('/scoreboard');
    await screen.findByRole('button', { name: ARTIFACT_TOGGLE });

    await switchMarket('China');

    await waitFor(() => expect(sectionToggle(ARTIFACT_TOGGLE)).toHaveAttribute('id', 'scoreboard-CN-artifact-toggle'));
    expect(sectionToggle(ARTIFACT_TOGGLE)).toHaveAttribute('aria-controls', 'scoreboard-CN-artifact-panel');
  });

  it('greys thin rows with closed windows and labels them Small sample', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(ARTIFACT_TOGGLE);
    const section = sectionFor(ARTIFACT_TITLE);

    const thin = rowFor(section, 'CANSLIM');
    expect(thin).toHaveTextContent('Small sample');
    expect(thin).toHaveTextContent('-0.3%');
    expect(statCell(rowFor(section, 'Minervini'), 'Positive')).toHaveStyle({ color: DARK_TEXT.primary });
  });

  it('tints medians beyond half a point green or red, leaves flat ones grey and never tints a thin row', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    const section = sectionFor(ARTIFACT_TITLE);

    expect(statCell(rowFor(section, 'Minervini'), 'Median')).toHaveTextContent('+0.9%');
    expect(statCell(rowFor(section, 'Minervini'), 'Median')).toHaveStyle({ color: DARK.success.main });
    expect(statCell(rowFor(section, 'Pocket Pivot'), 'Median')).toHaveTextContent('-1.4%');
    expect(statCell(rowFor(section, 'Pocket Pivot'), 'Median')).toHaveStyle({ color: DARK.error.main });
    expect(statCell(rowFor(section, 'Minervini'), 'Median excess')).toHaveTextContent('+0.1%');
    expect(statCell(rowFor(section, 'Minervini'), 'Median excess')).toHaveStyle({ color: DARK_TEXT.secondary });
    expect(statCell(rowFor(section, 'CANSLIM'), 'Median excess')).toHaveTextContent('-0.9%');
    expect(statCell(rowFor(section, 'CANSLIM'), 'Median excess')).toHaveStyle({ color: DARK_TEXT.secondary });
  });

  it('tints by the shown number, so a median of 0.46 shown as +0.5% is green', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);

    const vcpMedian = statCell(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP'), 'Median');
    expect(vcpMedian).toHaveTextContent('+0.5%');
    expect(vcpMedian).toHaveStyle({ color: DARK.success.main });
  });

  it('shows alpha a year with a true minus sign, tinted and bold only when significant', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);
    const section = sectionFor(ARTIFACT_TITLE);

    const significant = statCell(rowFor(section, 'Minervini'), 'Alpha');
    expect(significant).toHaveTextContent('+18.2%');
    expect(significant).toHaveStyle({ color: DARK.success.main, fontWeight: 600 });
    const negative = statCell(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP'), 'Alpha');
    expect(negative).toHaveTextContent('−31.5%');
    expect(negative).toHaveStyle({ color: DARK.error.main, fontWeight: 600 });
    for (const [name, shown] of [['Pocket Pivot', '+4.1%'], ['CANSLIM', '−7.4%']]) {
      const noise = statCell(rowFor(section, name), 'Alpha');
      expect(noise).toHaveTextContent(shown);
      expect(noise).toHaveStyle({ color: DARK_TEXT.secondary });
      expect(noise).not.toHaveStyle({ fontWeight: 600 });
    }
  });

  it('repeats alpha under the screen name for phones, which have no room for its column', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    const section = sectionFor(ARTIFACT_TITLE);

    expect(within(rowFor(section, 'Minervini')).getAllByRole('cell')[0]).toHaveTextContent('α +18.2% a year');
    expect(within(rowFor(section, 'Old Breakout')).getAllByRole('cell')[0]).not.toHaveTextContent('α');
  });

  it('tints and bolds the phone alpha caption only when significant, like its column', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    const section = sectionFor(ARTIFACT_TITLE);

    expect(within(rowFor(section, 'Minervini')).getByText('α +18.2% a year'))
      .toHaveStyle({ color: DARK.success.main, fontWeight: 600 });
    const noise = within(rowFor(section, 'Pocket Pivot')).getByText('α +4.1% a year');
    expect(noise).toHaveStyle({ color: DARK_TEXT.secondary });
    expect(noise).not.toHaveStyle({ fontWeight: 600 });
  });

  it('tints a significant alpha by its sign alone, however small', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);
    fireEvent.click(screen.getByRole('button', { name: '60 sessions' }));

    const small = statCell(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP'), 'Alpha');
    expect(small).toHaveTextContent('+0.3%');
    expect(small).toHaveStyle({ color: DARK.success.main, fontWeight: 600 });
  });

  it('shows a dash with its reason when alpha is unavailable, and a bare dash for a file written before it', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    openSection(PRE_FIX_TOGGLE);
    const section = sectionFor(ARTIFACT_TITLE);

    const short = statCell(rowFor(section, 'Old Breakout'), 'Alpha');
    expect(within(short).getByTitle('Under 30 days of data')).toHaveTextContent('—');
    expect(short).toHaveTextContent('Under 30 days of data');
    const before = statCell(rowFor(section, 'High Tight Flag'), 'Alpha');
    expect(before.textContent).toBe('—');
    expect(before.querySelector('[title]')).toBeNull();

    fireEvent.click(screen.getByRole('button', { name: '20 sessions' }));
    expect(within(statCell(rowFor(sectionFor(PRE_FIX_TITLE), 'VCP'), 'Alpha')).getByTitle('No benchmark prices to fit against'))
      .toHaveTextContent('—');
  });

  it('sorts by alpha with significant values first, then the rest, then unavailable ones', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    const section = sectionFor(ARTIFACT_TITLE);

    const header = within(section).getByRole('button', { name: 'Alpha' });
    expect(header).toHaveAttribute('title', ALPHA_HELP);
    fireEvent.click(header);
    expect(namesIn(section)).toEqual(['Minervini', 'Pocket Pivot', 'CANSLIM', 'Old Breakout', 'High Tight Flag']);
    expect(within(section).getByRole('columnheader', { name: 'Alpha' })).toHaveAttribute('aria-sort', 'descending');

    fireEvent.click(header);
    expect(namesIn(section)).toEqual(['Minervini', 'CANSLIM', 'Pocket Pivot', 'Old Breakout', 'High Tight Flag']);
    expect(within(section).getByRole('columnheader', { name: 'Alpha' })).toHaveAttribute('aria-sort', 'ascending');
  });

  it('labels a retired preset', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    expect(rowFor(sectionFor(ARTIFACT_TITLE), 'Old Breakout')).toHaveTextContent('Retired');
    expect(rowFor(sectionFor(ARTIFACT_TITLE), 'CANSLIM')).not.toHaveTextContent('Retired');
  });

  it('sorts by median excess, highest first, with thin rows after solid ones, then empty values, then no-pick cohorts', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    const section = sectionFor(ARTIFACT_TITLE);

    expect(namesIn(section)).toEqual(['Minervini', 'Old Breakout', 'CANSLIM', 'Pocket Pivot', 'High Tight Flag']);
    expect(within(section).getByRole('columnheader', { name: 'Median excess' })).toHaveAttribute('aria-sort', 'descending');
    expect(within(section).getByRole('columnheader', { name: 'Median' })).not.toHaveAttribute('aria-sort');
  });

  it('flips the active column and starts another column highest first, in every section', async () => {
    renderRoute('/scoreboard');
    const live = (await screen.findByText('Recorded live')).closest('section');
    const section = sectionFor(ARTIFACT_TITLE);

    fireEvent.click(within(section).getByRole('button', { name: 'Median excess' }));
    expect(namesIn(section)).toEqual(['Minervini', 'CANSLIM', 'Old Breakout', 'Pocket Pivot', 'High Tight Flag']);
    expect(within(section).getByRole('columnheader', { name: 'Median excess' })).toHaveAttribute('aria-sort', 'ascending');

    fireEvent.click(within(section).getByRole('button', { name: 'Median' }));
    expect(namesIn(section)).toEqual(['Minervini', 'Pocket Pivot', 'Old Breakout', 'CANSLIM', 'High Tight Flag']);
    expect(within(section).getByRole('columnheader', { name: 'Median' })).toHaveAttribute('aria-sort', 'descending');
    expect(within(section).getByRole('columnheader', { name: 'Median excess' })).not.toHaveAttribute('aria-sort');
    expect(within(live).getByRole('columnheader', { name: 'Median' })).toHaveAttribute('aria-sort', 'descending');
  });

  it('keeps per-row date ranges and a bare caption when the cohorts of a section span different dates', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');
    const section = sectionFor(ARTIFACT_TITLE);

    expect(within(section).getByRole('table', { name: '5-session windows' })).toBeInTheDocument();
    expect(rowFor(section, 'Minervini')).toHaveTextContent('2026-10-22 to 2026-10-29');
    expect(rowFor(section, 'CANSLIM')).toHaveTextContent('2026-10-27 to 2026-10-28');
  });

  it('names a horizon with no closed window when another horizon has closed', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    expect(within(sectionFor(ARTIFACT_TITLE)).queryByText(/Nothing here is a result/)).not.toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: '20 sessions' }));
    expect(within(sectionFor(ARTIFACT_TITLE)).getByText('No 20-session window has closed yet. Nothing here is a result.'))
      .toBeInTheDocument();
  });

  it('states the method, ledger range and missing sessions in the header', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    expect(screen.getByText('Recording since 2026-10-05 · Ledger through 2026-11-04 · 2 missing sessions')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'How this is scored' }));
    expect(screen.getByText('Entry is the first open after publication. Exit is the close of the Nth session.')).toBeInTheDocument();
    expect(screen.getByText('Except for alpha, returns are price only, in local currency, with no costs. Excess is against SPY.')).toBeInTheDocument();
    expect(screen.getByText('Funds that match a screen are included.')).toBeInTheDocument();
    expect(screen.getByText('Stocks that later delist can drop out as no price, which can flatter results.')).toBeInTheDocument();
    expect(screen.getByText(/A stock counts once per screen until its window ends/)).toBeInTheDocument();
    expect(screen.getByText("A pick is a stock newly entering the screen. Stocks on the list on the first replayed or recorded day, or on a day the screen's definition or the Stage calculation changed, are not counted.")).toBeInTheDocument();
    expect(screen.getByText('Effective dates count each date by how many picks it holds, so one busy day counts as about one.')).toBeInTheDocument();
    const rules = screen.getAllByRole('listitem').map((item) => item.textContent);
    expect(rules[rules.indexOf("A pick is a stock newly entering the screen. Stocks on the list on the first replayed or recorded day, or on a day the screen's definition or the Stage calculation changed, are not counted.") + 1])
      .toBe('A stock that returns after its window ends counts again.');
    expect(screen.getByText('Prices are as the provider reports them, so an unadjusted split can appear as a false move. Medians limit the effect.')).toBeInTheDocument();
    expect(screen.getByText(ALPHA_RULE)).toBeInTheDocument();
  });

  it('keeps the scoring method collapsed until it is opened', async () => {
    renderRoute('/scoreboard');
    const toggle = await screen.findByRole('button', { name: 'How this is scored' });
    const rule = screen.getByText('Funds that match a screen are included.');

    expect(toggle).toHaveAttribute('aria-expanded', 'false');
    expect(rule).not.toBeVisible();
    expect(screen.getByText('How each preset screen\'s picks moved after they were published.')).toBeVisible();

    fireEvent.click(toggle);

    expect(toggle).toHaveAttribute('aria-expanded', 'true');
    expect(rule).toBeVisible();
  });

  it('shows Scored since only when it differs from Recording since', async () => {
    renderRoute('/scoreboard?market=AU');

    expect(await screen.findByText('Recording since 2025-06-02 · Scored since 2025-11-04 · Ledger through 2026-11-04 · 0 missing sessions'))
      .toBeInTheDocument();
  });

  it('drops the benchmark sentence and prints no null benchmark when a market has none', async () => {
    renderRoute('/scoreboard?market=AU');
    const live = (await screen.findByText('Recorded live')).closest('section');

    expect(screen.getByText('Except for alpha, returns are price only, in local currency, with no costs.')).toBeInTheDocument();
    const row = rowFor(live, 'CANSLIM');
    expect(sampleOf(row)).toEqual(['64 closed · 11 dates', 'effective 7.3 · 0 pending · excess on 0']);
    expect(within(row).getAllByRole('cell').slice(2).map((cell) => cell.textContent))
      .toEqual(['+1.1%', '55%', '-', '-', '—']);
    expect(document.body).not.toHaveTextContent(/against|null|None|undefined/);
  });

  it('opens a deep link on its market and shows the all-pending state', async () => {
    renderRoute('/scoreboard?market=HK');

    expect(await screen.findByText(ALL_PENDING)).toBeInTheDocument();
    expect(screen.getByText('Except for alpha, returns are price only, in local currency, with no costs. Excess is against 2800.HK.')).toBeInTheDocument();
    expect(screen.getByRole('combobox', { name: 'Static market selector' })).toHaveTextContent('Hong Kong');
    expect(scoreboardFetches()).toEqual(['/static-data/g/g1/markets/hk/scoreboard.json']);
    expect(screen.queryByRole('button', { name: ARTIFACT_TOGGLE })).not.toBeInTheDocument();
  });

  it('has a nav item when the market advertises the asset', async () => {
    renderRoute('/scoreboard');
    expect(await screen.findByRole('link', { name: 'Scoreboard' })).toHaveAttribute('href', '/scoreboard');
  });

  it('has no nav item and fetches nothing when the market has no asset', async () => {
    renderRoute('/scoreboard?market=JP');

    expect(await screen.findByText('The scoreboard is not available for JP in this snapshot.')).toBeInTheDocument();
    expect(screen.queryByRole('link', { name: 'Scoreboard' })).not.toBeInTheDocument();
    expect(scoreboardFetches()).toEqual([]);
  });

  it('says so when the advertised file cannot be read', async () => {
    fetch.mockImplementation(async (url) => respondWith(url.endsWith('/manifest.json') ? manifest : null));
    renderRoute('/scoreboard');

    expect(await screen.findByText('The scoreboard is not available for US in this snapshot.')).toBeInTheDocument();
  });
});

const FACTOR_URL = '/static-data/g/g1/markets/us/factor_attribution.json';
const factorManifest = {
  ...manifest,
  markets: {
    ...manifest.markets,
    US: { ...manifest.markets.US, assets: { ...manifest.markets.US.assets, factor_attribution: { path: 'markets/us/factor_attribution.json' } } },
  },
};
const loadingsFit = (model, loadings, alpha) => ({
  model,
  alpha_daily: alpha / 25000,
  alpha_annualized_pct: alpha,
  alpha_t: -1.03,
  loadings,
  t_stats: Object.fromEntries(Object.keys(loadings).map((name) => [name, 5])),
  r_squared: 0.649,
  n_days: 242,
  hac_lags: 4,
});
const FACTOR_OK = {
  status: 'ok',
  factors_through: '2026-09-30',
  start: '2025-10-14',
  end: '2026-11-27',
  n_days: 283,
  avg_holdings: 35.8,
  days_after_factors: 41,
  fit_days: 242,
  fits: [
    loadingsFit('capm', { mkt_rf: 0.9 }, -4.7),
    loadingsFit('ff3', { mkt_rf: 0.9, smb3: 0.9, hml: 0.4 }, -7.9),
    loadingsFit('carhart4', { mkt_rf: 0.8, smb3: 1.0, hml: 0.4, mom: 0.2 }, -10.3),
    loadingsFit('ff5_mom', { mkt_rf: 0.7, smb: 1.0, hml: 0.3, rmw: -0.2, cma: -0.1, mom: 0.2 }, -11.6),
  ],
};
const EMPTY_FACTOR = { factors_through: '2026-09-30', n_days: 40, avg_holdings: 12, days_after_factors: 0, fit_days: 29, fits: [] };
const factorFile = (horizons) => ({
  schema_version: 'static-factor-attribution-v2',
  market: 'US',
  as_of_date: '2026-11-27',
  generated_at: '2026-11-28T02:00:00Z',
  factors: { kind: 'ken_french' },
  picks_since: '2025-10-13',
  picks_through: '2026-11-20',
  replayed_through: '2026-10-29',
  horizons: {
    5: { ...EMPTY_FACTOR, status: 'degenerate_fit', fit_days: 60, n_days: 60 },
    20: FACTOR_OK,
    60: { ...EMPTY_FACTOR, status: 'no_picks' },
    ...horizons,
  },
});
const serveFactor = (body, { scoreboard = scoreboardFixture } = {}) => fetch.mockImplementation(async (url) => respondWith({
  ...STATIC_FILES,
  '/static-data/manifest.json': factorManifest,
  '/static-data/g/g1/markets/us/scoreboard.json': scoreboard,
  [FACTOR_URL]: body,
}[url]));
const FACTOR_HEADING = 'Do Minervini picks beat the market after adjusting for risk?';
const factorHorizon = (name) => within(screen.getByRole('group', { name: 'Holding period' })).getByRole('button', { name });
const openFactorMethod = () => fireEvent.click(screen.getByRole('button', { name: 'How this is calculated' }));
const factorModels = () => within(screen.getByRole('group', { name: 'Factor model' })).getAllByRole('button').map((button) => button.textContent);

describe('StaticScoreboardPage factor attribution', () => {
  beforeEach(() => {
    vi.stubGlobal('fetch', vi.fn(async (url) => respondWith(STATIC_FILES[url])));
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    window.localStorage.clear();
  });

  it('opens at 20 sessions with the all-six alpha, names its picks under the method, and switches holding period', async () => {
    serveFactor(factorFile());
    renderRoute('/scoreboard');

    expect(await screen.findByText('\u221211.6%')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: FACTOR_HEADING })).toBeInTheDocument();
    expect(factorHorizon('20 sessions')).toHaveAttribute('aria-pressed', 'true');
    openFactorMethod();
    expect(screen.getByText(/^Picks are the Minervini top 10 each session, replayed through 2026-10-29 and recorded by the site after, counted from 2025-10-13 through 2026-11-20\./))
      .toBeInTheDocument();
    expect(screen.getByText('Every pick is held 20 sessions. The picks held each day form one equal-weight portfolio, and its daily return'
      + ' above the risk-free rate is regressed on Fama-French factors.')).toBeInTheDocument();
    expect(factorModels()).toEqual(['Market only', '+ Size & value', '+ Momentum', 'All six']);
    expect(screen.getByText(/factor data through 2026-09-30 \(Ken French, monthly\)\. 41 portfolio days after that are left out\./)).toBeInTheDocument();

    fireEvent.click(factorHorizon('5 sessions'));
    expect(screen.getByText('No stable fit')).toBeInTheDocument();
    expect(screen.queryByText('\u221211.6%')).not.toBeInTheDocument();

    fireEvent.click(factorHorizon('60 sessions'));
    expect(screen.getByText('No picks yet')).toBeInTheDocument();
    // The scoreboard's own horizon is untouched.
    expect(pressedHorizon()).toBe('5 sessions');
  });

  it.each([
    ['insufficient_overlap', 'Sample too short'],
    ['degenerate_fit', 'No stable fit'],
    ['no_picks', 'No picks yet'],
    ['no_factor_data', 'No factor data yet'],
  ])('shows the %s state', async (status, title) => {
    serveFactor(factorFile({ 20: { ...EMPTY_FACTOR, status } }));
    renderRoute('/scoreboard');

    expect(await screen.findByText(title)).toBeInTheDocument();
    // The card's own section: the scoreboard's phone captions give alpha a year too.
    expect(within(screen.getByText(title).closest('section')).queryByText(/a year/)).not.toBeInTheDocument();
  });

  it('sits after the live table and before the recovered sections', async () => {
    serveFactor(factorFile());
    renderRoute('/scoreboard');

    const card = await screen.findByRole('heading', { name: FACTOR_HEADING });
    const before = (earlier, later) => Boolean(earlier.compareDocumentPosition(later) & Node.DOCUMENT_POSITION_FOLLOWING);
    expect(before(screen.getByText('Recorded live'), card)).toBe(true);
    expect(before(card, screen.getByText('Recovered'))).toBe(true);
  });

  it('draws growth of 100 when the file has it, and leaves the chart out of a file written before it', async () => {
    const growth = { dates: ['2026-10-01', '2026-10-02'], picks: [1.01, 1.08], market: [1.0, 1.12] };
    const fits = FACTOR_OK.fits.map((fit) => ({ ...fit, expected: [1.0, 1.15] }));
    serveFactor(factorFile({ 20: { ...FACTOR_OK, growth, fits }, 60: FACTOR_OK }));
    renderRoute('/scoreboard');

    expect(await screen.findByRole('img', { name: 'Growth of 100 from 2026-10-01 to 2026-10-02: picks 108, expected from exposures 115, market 112.' }))
      .toBeInTheDocument();

    fireEvent.click(factorHorizon('60 sessions'));
    expect(screen.getByText('\u221211.6%')).toBeInTheDocument();
    expect(screen.queryByRole('heading', { name: 'Growth of 100' })).not.toBeInTheDocument();
  });

  it('is left out and never fetched when the market does not advertise it', async () => {
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    expect(screen.queryByRole('heading', { name: FACTOR_HEADING })).not.toBeInTheDocument();
    expect(fetch.mock.calls.map(([url]) => url)).not.toContain(FACTOR_URL);
  });

  it('is left out when the advertised file cannot be read, and the scoreboard still shows', async () => {
    serveFactor(null);
    renderRoute('/scoreboard');
    await screen.findByText('Recorded live');

    await waitFor(() => expect(fetch.mock.calls.map(([url]) => url)).toContain(FACTOR_URL));
    expect(screen.queryByRole('heading', { name: FACTOR_HEADING })).not.toBeInTheDocument();
  });

  const capm = (fields) => ({ ...FACTOR_OK, factors_through: '2026-11-27', days_after_factors: 0, fits: [loadingsFit('capm', { mkt_rf: 1.1 }, 3.2)], ...fields });
  const serveJapan = (horizons) => fetch.mockImplementation(async (url) => respondWith({
    ...STATIC_FILES,
    '/static-data/manifest.json': {
      ...manifest,
      markets: { ...manifest.markets, JP: { display_name: 'Japan', assets: { factor_attribution: { path: 'markets/jp/factor_attribution.json' } } } },
    },
    '/static-data/g/g1/markets/jp/factor_attribution.json': {
      ...factorFile(horizons),
      market: 'JP',
      factors: { kind: 'local_market', benchmark: '1306.T' },
      picks_since: '2026-10-22',
      replayed_through: null,
    },
  }[url]));

  it('names a local market fit, offers no model choice for its CAPM alone, and says the site recorded its picks', async () => {
    serveJapan({ 20: capm() });
    renderRoute('/scoreboard?market=JP');

    expect(await screen.findByText('+3.2%')).toBeInTheDocument();
    openFactorMethod();
    expect(screen.getByText('Every pick is held 20 sessions. The picks held each day form one equal-weight portfolio, and its daily return'
      + ' is regressed on the local market, 1306.T with dividends (CAPM).')).toBeInTheDocument();
    expect(screen.queryByRole('group', { name: 'Factor model' })).not.toBeInTheDocument();
    expect(screen.getByText('242 trading days, 35.8 holdings a day on average. Uses market data through 2026-11-27.')).toBeInTheDocument();
    expect(screen.getByText('Picks are the Minervini top 10 each session, recorded by the site, counted from 2026-10-22 through 2026-11-20.'
      + ' Daily returns with no stop-loss. A stock that delists can drop out for lack of prices.')).toBeInTheDocument();
    expect(screen.queryByText(/Ken French|Fama-French|Replayed/)).not.toBeInTheDocument();
  });

  it('draws a local market growth of 100 with no currency sign', async () => {
    const growth = { dates: ['2026-10-01', '2026-10-02'], picks: [1.01, 1.08], market: [1.0, 1.12] };
    serveJapan({ 20: capm({ growth, fits: capm().fits.map((fit) => ({ ...fit, expected: [1.0, 1.15] })) }) });
    renderRoute('/scoreboard?market=JP');

    expect(await screen.findByRole('img', { name: 'Growth of 100 from 2026-10-01 to 2026-10-02: picks 108, expected from exposures 115, market 112.' }))
      .toBeInTheDocument();
    const card = screen.getByRole('heading', { name: FACTOR_HEADING }).closest('section');
    expect(within(card).queryByText(/[$¥]/)).not.toBeInTheDocument();
  });

  it('says how many portfolio days a lagging benchmark leaves out, and names it while the fit waits', async () => {
    serveJapan({
      20: capm({ factors_through: '2026-11-20', days_after_factors: 5 }),
      60: { ...EMPTY_FACTOR, status: 'insufficient_overlap', factors_through: '2026-11-20', fit_days: 25, days_after_factors: 10 },
    });
    renderRoute('/scoreboard?market=JP');

    await screen.findByText('+3.2%');
    openFactorMethod();
    expect(screen.getByText('242 trading days, 35.8 holdings a day on average. Uses market data through 2026-11-20.'
      + ' 5 portfolio days after that are left out.')).toBeInTheDocument();
    fireEvent.click(factorHorizon('60 sessions'));
    expect(screen.getByText('Waiting for factor data')).toBeInTheDocument();
    expect(screen.getByText('25 of 40 portfolio days have 1306.T data through 2026-11-20; the fit needs 30.')).toBeInTheDocument();
    expect(screen.queryByText(/Ken French/)).not.toBeInTheDocument();
  });

  it('keeps its picked holding period when the market changes back to one already loaded', async () => {
    const withFactor = (market) => ({ ...manifest.markets[market], assets: { ...manifest.markets[market].assets, factor_attribution: { path: `markets/${market.toLowerCase()}/factor_attribution.json` } } });
    fetch.mockImplementation(async (url) => respondWith({
      ...STATIC_FILES,
      '/static-data/manifest.json': { ...manifest, markets: { ...manifest.markets, US: withFactor('US'), HK: withFactor('HK') } },
      [FACTOR_URL]: factorFile({ 60: FACTOR_OK }),
      '/static-data/g/g1/markets/hk/factor_attribution.json': {
        ...factorFile({ 60: capm() }), market: 'HK', factors: { kind: 'local_market', benchmark: '2800.HK' },
      },
    }[url]));
    renderRoute('/scoreboard');
    await screen.findByText('\u221211.6%');
    await switchMarket('Hong Kong');
    await screen.findByText('\u221211.6%');

    fireEvent.click(factorHorizon('60 sessions'));
    expect(screen.getByText('+3.2%')).toBeInTheDocument();
    await switchMarket('United States');

    expect(await screen.findByText('\u221211.6%')).toBeInTheDocument();
    expect(factorHorizon('60 sessions')).toHaveAttribute('aria-pressed', 'true');
  });

  it('still shows when the scoreboard cannot be read', async () => {
    serveFactor(factorFile(), { scoreboard: null });
    renderRoute('/scoreboard');

    expect(await screen.findByText('The scoreboard is not available for US in this snapshot.')).toBeInTheDocument();
    expect(await screen.findByText('\u221211.6%')).toBeInTheDocument();
  });
});
