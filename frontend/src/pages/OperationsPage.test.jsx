import { act, cleanup, fireEvent, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vitest';

import { Link, MemoryRouter, useLocation } from 'react-router-dom';

import { renderWithProviders } from '../test/renderWithProviders';
import OperationsPage from './OperationsPage';

const fetchAlerts = vi.fn();
const acknowledgeAlert = vi.fn();
const fetchOperationsJobs = vi.fn();
const cancelOperationsJob = vi.fn();
const releasePipelineChain = vi.fn();
const useRuntimeActivity = vi.fn();
const getBootstrapStatus = vi.fn();
const getScheduledTasks = vi.fn();
const getContentSources = vi.fn();
const runtimeState = vi.hoisted(() => ({ features: { themes: true } }));

vi.mock('../api/themes', () => ({
  getContentSources: (...args) => getContentSources(...args),
}));

function LocationProbe() {
  const { pathname, hash } = useLocation();
  return <span data-testid="location">{pathname + hash}</span>;
}

// Selects a tab through the URL hash, the way a shared link does. `links`
// renders beside the page, like the app's nav.
function page(tab, links = null) {
  return (
    <MemoryRouter initialEntries={[tab ? `/operations#${tab}` : '/operations']}>
      <OperationsPage />
      {links}
      <LocationProbe />
    </MemoryRouter>
  );
}

function renderPage(tab, links) {
  return renderWithProviders(page(tab, links));
}

vi.mock('../contexts/RuntimeContext', () => ({
  useRuntime: () => runtimeState,
}));

vi.mock('../api/telemetry', () => ({
  fetchAlerts: (...args) => fetchAlerts(...args),
  acknowledgeAlert: (...args) => acknowledgeAlert(...args),
}));

vi.mock('../api/operations', () => ({
  fetchOperationsJobs: (...args) => fetchOperationsJobs(...args),
  cancelOperationsJob: (...args) => cancelOperationsJob(...args),
  releasePipelineChain: (...args) => releasePipelineChain(...args),
}));

vi.mock('../api/appRuntime', () => ({
  getBootstrapStatus: (...args) => getBootstrapStatus(...args),
}));

vi.mock('../hooks/useRuntimeActivity', () => ({
  useRuntimeActivity: (...args) => useRuntimeActivity(...args),
}));

vi.mock('../api/tasks', () => ({
  getScheduledTasks: (...args) => getScheduledTasks(...args),
  triggerTask: vi.fn(),
}));

const SUMMARY_US = {
  market: 'US',
  freshness_lag: { lag_seconds: 1800, last_refresh_at_epoch: 1700000000 },
  benchmark_age: { age_seconds: 3600, benchmark_symbol: 'SPY' },
  universe_drift: { current_size: 5000, prior_size: 4990, delta: 10 },
  completeness_distribution: {
    bucket_counts: { '0-25': 50, '25-50': 100, '50-75': 200, '75-90': 1000, '90-100': 3650 },
    symbols_total: 5000,
  },
  extraction_today: { by_language: {} },
};

const ALERT_US = {
  id: 1,
  market: 'US',
  metric_key: 'freshness_lag',
  severity: 'warning',
  state: 'open',
  owner: 'us-ops',
  title: '[WARNING] freshness_lag on US',
  description: 'freshness_lag = 9000.00 crossed the warning threshold (7200) on market US.',
  metrics: { value: 9000, thresholds: { warning: 7200, critical: 21600 } },
  opened_at: '2026-04-15T12:34:56+00:00',
  acknowledged_at: null,
  acknowledged_by: null,
  closed_at: null,
};

const OPERATIONS_PAYLOAD = {
  jobs: [
    {
      task_id: 'task-fetch-hk',
      task_name: 'app.tasks.cache_tasks.smart_refresh_cache',
      queue: 'data_fetch_hk',
      market: 'HK',
      state: 'waiting',
      worker: null,
      age_seconds: 45,
      wait_reason: 'waiting_for_external_fetch_global',
      heartbeat_lag_seconds: null,
      cancel_strategy: 'revoke_and_remove_from_queue',
      progress_mode: 'determinate',
      percent: 60,
      current: 600,
      total: 1000,
      message: 'Batch 3/5 · refreshing prices',
    },
    {
      task_id: 'task-scan-us',
      task_name: 'app.tasks.scan_tasks.run_bulk_scan',
      queue: 'user_scans_us',
      market: 'US',
      state: 'running',
      worker: 'userscans-us@host',
      age_seconds: 120,
      wait_reason: null,
      heartbeat_lag_seconds: null,
      cancel_strategy: 'scan_cancel',
      progress_mode: 'indeterminate',
      percent: null,
      current: null,
      total: null,
      message: 'Running scan',
    },
  ],
  queues: [
    { queue: 'data_fetch_hk', depth: 1, oldest_age_seconds: 45 },
    { queue: 'user_scans_us', depth: 0, oldest_age_seconds: null },
  ],
  workers: [
    { worker: 'general@host', status: 'online', queues: ['celery'], active: 0, reserved: 0, scheduled: 0 },
    { worker: 'userscans-us@host', status: 'online', queues: ['user_scans_us'], active: 1, reserved: 0, scheduled: 0 },
  ],
  leases: {
    external_fetch_global: {
      task_id: 'task-fetch-us',
      task_name: 'app.tasks.cache_tasks.smart_refresh_cache',
      started_at: '2026-04-18T11:50:00Z',
    },
    market_workload: {
      US: { task_id: 'task-scan-us', task_name: 'app.tasks.scan_tasks.run_bulk_scan' },
      HK: null,
      JP: null,
      TW: null,
    },
  },
  generated_at: '2026-04-18T12:00:00Z',
};

describe('OperationsPage', () => {
  beforeEach(() => {
    runtimeState.features = { themes: true };
    delete runtimeState.enabledMarkets;
    delete runtimeState.supportedMarkets;
    delete runtimeState.deploymentMarkets;
    getScheduledTasks.mockResolvedValue({ tasks: [], total_tasks: 0 });
    vi.clearAllMocks();
    getContentSources.mockResolvedValue([]);
    fetchAlerts.mockResolvedValue({ summaries: [SUMMARY_US], alerts: [ALERT_US] });
    fetchOperationsJobs.mockResolvedValue(OPERATIONS_PAYLOAD);
    getBootstrapStatus.mockResolvedValue({
      market_stages: { US: { breadth: 'ready', exposure: 'ready', groups: 'ready' } },
      features: { cot: 'ready', options: 'disabled', social: 'disabled' },
    });
    cancelOperationsJob.mockResolvedValue({
      status: 'accepted',
      cancel_strategy: 'scan_cancel',
      message: 'Cancelled task-scan-us',
    });
    useRuntimeActivity.mockReturnValue({
      data: {
        bootstrap: {
          background_warning: 'Additional data loading continues in the background.',
        },
        markets: [
          {
            market: 'US',
            lifecycle: 'daily_refresh',
            stage_label: 'Scan',
            status: 'running',
            percent: 42,
            current: 42,
            total: 100,
            message: 'Running market scan',
            task_name: 'build_daily_snapshot',
            updated_at: '2026-04-18T12:00:00Z',
          },
        ],
      },
      isLoading: false,
      isError: false,
    });
  });

  it('renders market activity, job console, and telemetry sections', async () => {
    renderPage();

    expect(screen.getByText('Market activity')).toBeInTheDocument();
    expect(screen.getByText('Scan')).toBeInTheDocument();
    expect(screen.getByText(/Running market scan/)).toBeInTheDocument();
    expect(screen.getByText(/Additional data loading continues in the background/)).toBeInTheDocument();
    expect(await screen.findByText('Data freshness')).toBeInTheDocument();

    fireEvent.click(screen.getByRole('tab', { name: /Jobs/ }));
    expect(screen.getByText('Job console')).toBeInTheDocument();
    expect(screen.getByText('Lease status')).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getAllByText('app.tasks.cache_tasks.smart_refresh_cache').length).toBeGreaterThan(0);
    });
    expect(screen.getByText('waiting_for_external_fetch_global')).toBeInTheDocument();
    expect(screen.getByText(/600\/1000/)).toBeInTheDocument();
    expect(screen.getByText(/Batch 3\/5 · refreshing prices/)).toBeInTheDocument();
    expect(screen.getByText('External Fetch Lease')).toBeInTheDocument();
    expect(screen.getByRole('heading', { name: 'Workers' })).toBeInTheDocument();
    expect(screen.getAllByText('Queues').length).toBeGreaterThan(0);

    fireEvent.click(screen.getByRole('tab', { name: /Alerts/ }));
    expect(await screen.findByText('warning')).toBeVisible();
    expect(screen.queryByText(/No active alerts/)).not.toBeInTheDocument();
    expect(screen.getByText('open')).toBeVisible();
  });

  describe('tabs', () => {
    it('shows the open-alert count on the Alerts tab and the alerts table once it is selected', async () => {
      renderPage();

      const alertsTab = screen.getByRole('tab', { name: /Alerts/ });
      expect(await within(alertsTab).findByText('1')).toBeInTheDocument();
      expect(screen.queryByRole('columnheader', { name: 'Severity' })).not.toBeInTheDocument();

      fireEvent.click(alertsTab);

      expect(await screen.findByRole('columnheader', { name: 'Severity' })).toBeVisible();
      expect(screen.getByText('us-ops')).toBeVisible();
      expect(screen.getByTestId('location')).toHaveTextContent('/operations#alerts');
    });

    it('counts stuck jobs on the Jobs tab', async () => {
      fetchOperationsJobs.mockResolvedValue({
        ...OPERATIONS_PAYLOAD,
        jobs: [
          { ...OPERATIONS_PAYLOAD.jobs[0], task_id: 'a', state: 'stuck' },
          { ...OPERATIONS_PAYLOAD.jobs[1], task_id: 'b', state: 'stuck' },
          { ...OPERATIONS_PAYLOAD.jobs[1], task_id: 'c', state: 'running' },
        ],
      });
      renderPage();

      expect(await within(screen.getByRole('tab', { name: /Jobs/ })).findByText('2')).toBeInTheDocument();
      expect(screen.getByRole('tab', { name: 'Overview' })).toBeInTheDocument();
    });

    it('counts failing theme content sources on the Sources tab', async () => {
      getContentSources.mockResolvedValue([
        { id: 1, name: 'Feed A', source_type: 'rss', is_active: true, social_managed: false, consecutive_failures: 3 },
        { id: 2, name: 'Feed B', source_type: 'rss', is_active: true, social_managed: false, consecutive_failures: 0 },
      ]);
      renderPage();

      expect(await within(screen.getByRole('tab', { name: /Sources/ })).findByText('1')).toBeInTheDocument();
      expect(getContentSources).toHaveBeenCalledWith(false);
    });

    it('flags Alerts and Sources with ! when their data fails to load', async () => {
      fetchAlerts.mockRejectedValue(new Error('backend down'));
      getContentSources.mockRejectedValue(new Error('backend down'));
      renderPage();

      expect(await screen.findByRole('tab', { name: /^Alerts\s*!$/ })).toBeInTheDocument();
      expect(await screen.findByRole('tab', { name: /^Sources\s*!$/ })).toBeInTheDocument();
    });

    it('lists Schedules and Exposure research only for the features that back them', () => {
      renderPage();
      expect(screen.queryByRole('tab', { name: /Schedules/ })).not.toBeInTheDocument();
      expect(screen.getByRole('tab', { name: /Exposure research/ })).toBeInTheDocument();
    });

    it('falls back to Overview for an unknown hash or a tab that is not shown', () => {
      renderPage('exposure');
      expect(screen.getByRole('tab', { name: /Exposure research/, selected: true })).toBeInTheDocument();
      cleanup();

      runtimeState.features = { themes: false };
      renderPage('exposure');
      expect(screen.getByRole('tab', { name: 'Overview', selected: true })).toBeInTheDocument();
      cleanup();

      renderPage('nonsense');
      expect(screen.getByRole('tab', { name: 'Overview', selected: true })).toBeInTheDocument();
    });

    it('opens a linked tab once the feature that shows it loads', () => {
      runtimeState.features = { themes: true };
      const { rerender } = renderPage('schedules');
      expect(screen.getByRole('tab', { name: 'Overview', selected: true })).toBeInTheDocument();

      runtimeState.features = { themes: true, tasks: true };
      rerender(page('schedules'));
      expect(screen.getByRole('tab', { name: 'Schedules', selected: true })).toBeInTheDocument();
    });

    it('opens the Jobs tab and scrolls to Lease status for #lease-status, on load and from a link', async () => {
      const original = Element.prototype.scrollIntoView;
      onTestFinished(() => { Element.prototype.scrollIntoView = original; });
      const scrollIntoView = vi.fn();
      Element.prototype.scrollIntoView = scrollIntoView;
      renderPage('lease-status');

      expect(screen.getByRole('tab', { name: /Jobs/, selected: true })).toBeInTheDocument();
      expect(scrollIntoView).toHaveBeenCalledTimes(1);
      expect(scrollIntoView.mock.contexts[0].id).toBe('lease-status');
      cleanup();
      scrollIntoView.mockClear();

      renderPage(null, <Link to="#lease-status">See its claim</Link>);
      expect(screen.getByRole('tab', { name: 'Overview', selected: true })).toBeInTheDocument();
      expect(scrollIntoView).not.toHaveBeenCalled();

      fireEvent.click(screen.getByRole('link', { name: 'See its claim' }));

      expect(screen.getByRole('tab', { name: /Jobs/, selected: true })).toBeInTheDocument();
      expect(scrollIntoView).toHaveBeenCalledTimes(1);
      expect(screen.getByText('Lease status')).toBeVisible();
    });

    it('returns to Overview when a nav link opens bare /operations', () => {
      renderPage('jobs', <Link to="/operations">Header link</Link>);
      expect(screen.getByRole('tab', { name: /Jobs/, selected: true })).toBeInTheDocument();

      fireEvent.click(screen.getByRole('link', { name: 'Header link' }));

      expect(screen.getByRole('tab', { name: 'Overview', selected: true })).toBeInTheDocument();
    });

    it('keeps the router state of the entry when a tab is clicked', () => {
      function StateProbe() {
        return <span data-testid="state">{JSON.stringify(useLocation().state)}</span>;
      }
      renderWithProviders(
        <MemoryRouter initialEntries={[{ pathname: '/operations', state: { from: 'social' } }]}>
          <OperationsPage />
          <StateProbe />
        </MemoryRouter>,
      );

      fireEvent.click(screen.getByRole('tab', { name: /Alerts/ }));

      expect(screen.getByTestId('state')).toHaveTextContent('{"from":"social"}');
    });

    it('keeps job filters when switching tabs', () => {
      renderPage('jobs');
      fireEvent.change(screen.getByLabelText('Task search'), { target: { value: 'scan' } });

      fireEvent.click(screen.getByRole('tab', { name: 'Overview' }));
      fireEvent.click(screen.getByRole('tab', { name: /Jobs/ }));

      expect(screen.getByLabelText('Task search')).toHaveValue('scan');
    });
  });

  it('shows each market as a Data freshness row', async () => {
    renderPage();

    const row = (await screen.findByText('5000')).closest('tr');
    expect(within(row).getAllByRole('cell').map((cell) => cell.textContent)).toEqual([
      'US', '30m', '1h', '5000+10', '1%',
    ]);
  });

  it('names a scheduled job in the job console as the schedule does, keeping its Celery name', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      jobs: [{
        ...OPERATIONS_PAYLOAD.jobs[1],
        task_id: 'task-pipeline-hk',
        task_name: 'app.tasks.daily_market_pipeline_tasks.queue_daily_market_pipeline',
        display_name: 'Daily Market Pipeline (HK)',
      }],
    });

    renderPage('jobs');

    const name = await screen.findByText('Daily Market Pipeline (HK)');
    const cell = name.closest('td');
    expect(within(cell).getByText('app.tasks.daily_market_pipeline_tasks.queue_daily_market_pipeline')).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('Task search'), { target: { value: 'pipeline (hk' } });
    expect(screen.getByText('Daily Market Pipeline (HK)')).toBeInTheDocument();
  });

  describe('polling', () => {
    beforeEach(() => {
      vi.useFakeTimers({ shouldAdvanceTime: true });
      runtimeState.features = { themes: true, tasks: true };
    });

    afterEach(() => {
      vi.useRealTimers();
    });

    const advance = (ms) => act(async () => {
      await vi.advanceTimersByTimeAsync(ms);
    });

    it('keeps Overview coverage fresh by polling the scheduled task list', async () => {
      renderPage();
      await waitFor(() => expect(getScheduledTasks).toHaveBeenCalledTimes(1));

      await advance(30_000);

      await waitFor(() => expect(getScheduledTasks).toHaveBeenCalledTimes(2));
    });

    it('stops polling schedules and content sources while their tabs are hidden', async () => {
      renderPage('jobs');
      await waitFor(() => {
        expect(getScheduledTasks).toHaveBeenCalledTimes(1);
        expect(getContentSources).toHaveBeenCalledTimes(1);
      });

      await advance(65_000);

      expect(getScheduledTasks).toHaveBeenCalledTimes(1);
      expect(getContentSources).toHaveBeenCalledTimes(1);
    });

    it('refreshes a panel as soon as its tab is shown again', async () => {
      renderPage('jobs');
      await waitFor(() => expect(getScheduledTasks).toHaveBeenCalledTimes(1));

      fireEvent.click(screen.getByRole('tab', { name: /Schedules/ }));
      await waitFor(() => expect(getScheduledTasks).toHaveBeenCalledTimes(2));

      fireEvent.click(screen.getByRole('tab', { name: /Sources/ }));
      await waitFor(() => expect(getContentSources).toHaveBeenCalledTimes(2));
    });
  });

  it('shows scheduled jobs only when the tasks feature is enabled', async () => {
    const { unmount } = renderPage('schedules');
    expect(screen.queryByRole('heading', { name: 'Scheduled jobs' })).not.toBeInTheDocument();
    unmount();

    runtimeState.features = { themes: true, tasks: true };
    renderPage('schedules');

    expect(screen.getByRole('heading', { name: 'Scheduled jobs' })).toBeInTheDocument();
    expect(await screen.findByText(/No scheduled tasks/)).toBeInTheDocument();
  });

  it('clicking Ack calls acknowledgeAlert', async () => {
    acknowledgeAlert.mockResolvedValue({ ...ALERT_US, state: 'acknowledged' });
    renderPage('alerts');

    const ackButton = await screen.findByRole('button', { name: /ack/i });
    fireEvent.click(ackButton);

    await waitFor(() => {
      expect(acknowledgeAlert).toHaveBeenCalledWith(1, 'operator');
    });
  });

  const confirmCancel = async (index = 0) => {
    const cancelButtons = await screen.findAllByRole('button', { name: /cancel/i });
    fireEvent.click(cancelButtons[index]);
    const dialog = await screen.findByRole('dialog');
    fireEvent.click(within(dialog).getAllByRole('button').at(-1));
    return dialog;
  };

  it('confirms with the plain-language effect before cancelling, and sends the strategy it showed', async () => {
    renderPage('jobs');

    const cancelButtons = await screen.findAllByRole('button', { name: /cancel/i });
    fireEvent.click(cancelButtons[0]);

    const dialog = await screen.findByRole('dialog');
    expect(within(dialog).getByText('Remove from queue — it never runs.')).toBeInTheDocument();
    expect(cancelOperationsJob).not.toHaveBeenCalled();

    fireEvent.click(within(dialog).getByRole('button', { name: 'Cancel' }));

    await waitFor(() => {
      expect(cancelOperationsJob).toHaveBeenCalledWith('task-fetch-hk', 'revoke_and_remove_from_queue');
    });
  });

  describe('when the jobs request fails (#567)', () => {
    it('says so in every jobs section instead of rendering empty data as healthy', async () => {
      fetchOperationsJobs.mockRejectedValue(new Error('backend down'));
      renderPage('jobs');

      // The jobs table, Lease status, Queues and Workers.
      await waitFor(
        () => expect(screen.getAllByText('Failed to load Operations job inventory.')).toHaveLength(4),
        { timeout: 4000 },
      );
      // An empty fallback would claim nothing holds the lease.
      expect(screen.queryByText('No task currently holds the external fetch lease.')).not.toBeInTheDocument();
      expect(screen.queryByText('No pipeline chain claims are held.')).not.toBeInTheDocument();
      expect(screen.queryByText('No queue data available.')).not.toBeInTheDocument();
      expect(screen.queryByText('No worker inspect data available.')).not.toBeInTheDocument();
      // Visible from every tab, unlike the errors inside the Jobs panel.
      expect(screen.getByRole('tab', { name: /^Jobs\s*!$/ })).toBeInTheDocument();
    });

    it('keeps the last known data, marked as such, when a refetch fails', async () => {
      const { queryClient } = renderPage('jobs');
      expect(await screen.findByText('External Fetch Lease')).toBeInTheDocument();

      fetchOperationsJobs.mockRejectedValue(new Error('backend down'));
      await act(() => queryClient.refetchQueries({ queryKey: ['operations', 'jobs'] }));

      await waitFor(
        () => expect(screen.getAllByText(/Couldn't refresh\. Showing the last known status from/)).toHaveLength(4),
        { timeout: 4000 },
      );
      // With the date: data from yesterday must not read as today's.
      expect(screen.getAllByText(new RegExp(new Date().toLocaleDateString().replace(/[.*+?^${}()|[\]\\/]/g, '\\$&')))
        .length).toBeGreaterThanOrEqual(4);
      // The lease holder from the last success is still shown, not hidden.
      expect(screen.getAllByText(/task-fetch-us/).length).toBeGreaterThan(0);
      expect(screen.queryByText('Failed to load Operations job inventory.')).not.toBeInTheDocument();
    });
  });

  describe('pipeline chain claims', () => {
    const withClaim = {
      ...OPERATIONS_PAYLOAD,
      leases: {
        ...OPERATIONS_PAYLOAD.leases,
        pipeline_chain: {
          HK: { task_id: 'tok-hk', task_name: 'daily_market_pipeline', started_at: '2026-10-13T08:30:00Z', ttl_seconds: 7200 },
        },
      },
    };

    it('says when no pipeline holds a claim', async () => {
      renderPage('jobs');

      expect(await screen.findByText('No pipeline chain claims are held.')).toBeInTheDocument();
    });

    it('releases a claim only after confirming, with the token it showed', async () => {
      fetchOperationsJobs.mockResolvedValue(withClaim);
      releasePipelineChain.mockResolvedValue({ status: 'accepted', cancel_strategy: 'release_pipeline_chain', message: 'ok' });
      renderPage('jobs');

      expect(await screen.findByText('Claim: tok-hk')).toBeInTheDocument();
      fireEvent.click(screen.getByRole('button', { name: 'Release HK pipeline chain claim' }));
      const dialog = await screen.findByRole('dialog');
      expect(within(dialog).getByText(/otherwise the next Run starts a second pipeline/)).toBeInTheDocument();
      expect(releasePipelineChain).not.toHaveBeenCalled();

      fireEvent.click(within(dialog).getByRole('button', { name: 'Release' }));

      await waitFor(() => expect(releasePipelineChain).toHaveBeenCalledWith('HK', 'tok-hk'));
    });

    it('says why when the claim was already gone', async () => {
      fetchOperationsJobs.mockResolvedValue(withClaim);
      releasePipelineChain.mockResolvedValue({
        status: 'blocked', cancel_strategy: 'release_pipeline_chain', message: 'The HK pipeline chain claim tok-hk is no longer held.',
      });
      renderPage('jobs');

      fireEvent.click(await screen.findByRole('button', { name: 'Release HK pipeline chain claim' }));
      fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Release' }));

      expect(await screen.findByText(/is no longer held/)).toBeInTheDocument();
    });
  });

  it('backing out of the dialog does not cancel', async () => {
    renderPage('jobs');

    fireEvent.click((await screen.findAllByRole('button', { name: /cancel/i }))[0]);
    fireEvent.click(within(await screen.findByRole('dialog')).getByRole('button', { name: 'Back' }));

    await waitFor(() => expect(screen.queryByRole('dialog')).not.toBeInTheDocument());
    expect(cancelOperationsJob).not.toHaveBeenCalled();
  });

  it('says why when the job moved before the cancel landed (409)', async () => {
    cancelOperationsJob.mockRejectedValue({
      response: { status: 409, data: { detail: 'Job moved to running, so this action no longer applies. Refresh and retry.' } },
    });
    renderPage('jobs');

    await confirmCancel();

    expect(await screen.findByText(/Job moved to running/)).toBeInTheDocument();
  });

  it('shows Cancel requested instead of the button until the job leaves', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      jobs: [
        {
          ...OPERATIONS_PAYLOAD.jobs[1],
          cancel_requested_at: '2026-10-13T10:00:00+00:00',
          cancel_requested_strategy: 'scan_cancel',
        },
      ],
    });
    renderPage('jobs');

    expect(await screen.findByText('Cancel requested')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Cancel scan' })).not.toBeInTheDocument();
  });

  it('labels the live force-release action instead of Unavailable', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      jobs: [
        {
          ...OPERATIONS_PAYLOAD.jobs[1],
          state: 'stale',
          cancel_strategy: 'force_release_market_lease',
        },
      ],
    });
    renderPage('jobs');

    fireEvent.click(await screen.findByRole('button', { name: 'Force release' }));
    expect(
      within(await screen.findByRole('dialog')).getByText(/the worker may still be running; use only if it is dead/),
    ).toBeInTheDocument();
  });

  it('clears the Working state after a cancel mutation settles', async () => {
    let resolveCancel;
    cancelOperationsJob.mockImplementation(
      () =>
        new Promise((resolve) => {
          resolveCancel = resolve;
        })
    );

    renderPage('jobs');

    await confirmCancel();

    expect(await screen.findByRole('button', { name: /working/i })).toBeDisabled();

    resolveCancel({
      status: 'accepted',
      cancel_strategy: 'revoke_and_remove_from_queue',
      message: 'Removed task-fetch-hk',
    });

    await waitFor(() => {
      expect(screen.queryByRole('button', { name: /working/i })).not.toBeInTheDocument();
      expect(screen.getAllByRole('button', { name: /cancel/i })[0]).toBeEnabled();
    });
  });

  it('shows empty-state message when no alerts active', async () => {
    fetchAlerts.mockResolvedValue({ summaries: [SUMMARY_US], alerts: [] });
    renderPage('alerts');

    await waitFor(() => {
      expect(screen.getByText(/No active alerts/)).toBeInTheDocument();
    });
  });

  it('keeps runtime activity cards visible when the activity poll errors', async () => {
    useRuntimeActivity.mockReturnValue({
      data: {
        bootstrap: {
          background_warning: 'Additional data loading continues in the background.',
        },
        markets: [
          {
            market: 'US',
            lifecycle: 'daily_refresh',
            stage_label: 'Price Refresh',
            status: 'running',
            percent: 42,
            current: 42,
            total: 100,
            message: 'Refreshing prices',
            task_name: 'smart_refresh_cache',
            updated_at: '2026-04-18T12:00:00Z',
          },
        ],
      },
      isLoading: false,
      isError: true,
    });

    renderPage();

    expect(screen.getByText('Price Refresh')).toBeInTheDocument();
    expect(screen.getByText(/Refreshing prices/)).toBeInTheDocument();
    expect(screen.getByText(/Failed to refresh runtime activity/)).toBeInTheDocument();
  });

  it('derives percent for determinate jobs that only expose counts', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      jobs: [
        {
          task_id: 'task-fetch-hk',
          task_name: 'app.tasks.cache_tasks.smart_refresh_cache',
          queue: 'data_fetch_hk',
          market: 'HK',
          state: 'running',
          worker: 'datafetch-global@host',
          age_seconds: 45,
          wait_reason: null,
          heartbeat_lag_seconds: 5,
          cancel_strategy: 'unsupported',
          progress_mode: 'determinate',
          percent: null,
          current: 600,
          total: 1000,
          message: 'Batch 3/5 · refreshing prices',
        },
      ],
    });

    renderPage('jobs');

    expect(await screen.findByText(/60%/)).toBeInTheDocument();
    expect(screen.getByText(/600\/1000/)).toBeInTheDocument();
    expect(screen.getByText(/Batch 3\/5 · refreshing prices/)).toBeInTheDocument();
  });

  it('opens with market coverage that names a market enabled without workers', async () => {
    runtimeState.enabledMarkets = ['US', 'JP'];
    runtimeState.supportedMarkets = ['US', 'HK', 'JP'];
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      queues: [
        { queue: 'user_scans_us', depth: 0, oldest_age_seconds: null, consumers: 1 },
        { queue: 'data_fetch_jp', depth: 0, oldest_age_seconds: null, consumers: 0 },
      ],
    });

    renderPage();

    expect(await screen.findByText('1 market needs attention: JP.')).toBeInTheDocument();
    expect(screen.getByText('No worker fetches its prices (data_fetch_jp).')).toBeInTheDocument();
    // HK has a queued job, so it is active and gets a coverage row too.
    expect(screen.getAllByRole('rowheader').map((cell) => cell.textContent)).toEqual(['US', 'JP', 'HK']);
  });

  it("blames the deployment's ENABLED_MARKETS for an app market it does not run", async () => {
    runtimeState.enabledMarkets = ['US', 'JP'];
    runtimeState.supportedMarkets = ['US', 'HK', 'JP'];
    runtimeState.deploymentMarkets = ['US', 'HK'];
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      queues: [
        { queue: 'user_scans_us', depth: 0, oldest_age_seconds: null, consumers: 1 },
        { queue: 'data_fetch_jp', depth: 0, oldest_age_seconds: null, consumers: 0 },
      ],
    });

    renderPage();

    expect(await screen.findByText('1 market needs attention: JP.')).toBeInTheDocument();
    expect(screen.getByText("Enabled in the app, but not in this deployment's ENABLED_MARKETS, so nothing runs it."))
      .toBeInTheDocument();
    expect(screen.queryByText('No worker fetches its prices (data_fetch_jp).')).not.toBeInTheDocument();
  });

  it('feeds each market its daily pipeline run from the scheduled task list', async () => {
    runtimeState.features = { themes: true, tasks: true };
    runtimeState.enabledMarkets = ['US'];
    runtimeState.supportedMarkets = ['US'];
    const startedAt = new Date(Date.now() - 6 * 3600 * 1000).toISOString();
    getScheduledTasks.mockResolvedValue({
      tasks: [{
        name: 'daily-market-pipeline-us',
        display_name: 'Daily Market Pipeline (US)',
        description: 'Runs price refresh',
        schedule_description: '16:30 ET',
        market: 'US',
        is_enabled: true,
        last_run: { status: 'dispatched', started_at: startedAt },
      }],
      total_tasks: 1,
    });

    renderPage();

    const usRow = (await screen.findByRole('rowheader', { name: 'US' })).closest('tr');
    await waitFor(() => expect(within(usRow).getByText('6h ago')).toBeInTheDocument());
  });

  it('puts queues, idle leases and telemetry of inactive markets behind disclosures', async () => {
    runtimeState.enabledMarkets = ['US'];
    runtimeState.supportedMarkets = ['US', 'HK', 'DE'];
    fetchAlerts.mockResolvedValue({ summaries: [SUMMARY_US, { ...SUMMARY_US, market: 'DE' }], alerts: [] });
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      queues: [
        ...OPERATIONS_PAYLOAD.queues,
        { queue: 'data_fetch_de', depth: 0, oldest_age_seconds: null, consumers: 0 },
      ],
      leases: {
        ...OPERATIONS_PAYLOAD.leases,
        market_workload: { US: OPERATIONS_PAYLOAD.leases.market_workload.US, HK: null, DE: null },
      },
    });

    renderPage('jobs');

    // HK has a queued job, so it stays; DE has nothing, so it waits behind
    // one disclosure per section.
    const jobToggles = await screen.findAllByRole('button', { name: 'Inactive markets (1): DE' });
    expect(jobToggles).toHaveLength(2);
    expect(screen.getAllByText('data_fetch_hk').length).toBeGreaterThan(0);
    expect(screen.queryByText('data_fetch_de')).not.toBeInTheDocument();
    expect(screen.getByText('HK:')).toBeInTheDocument();
    expect(screen.queryByText('DE:')).not.toBeInTheDocument();

    jobToggles.forEach((toggle) => fireEvent.click(toggle));

    expect(screen.getByText('data_fetch_de')).toBeVisible();
    expect(screen.getByText('DE:')).toBeVisible();

    fireEvent.click(screen.getByRole('tab', { name: 'Overview' }));
    const freshnessToggle = await screen.findByRole('button', { name: 'Inactive markets (1): DE' });
    expect(screen.queryByText('DE')).not.toBeInTheDocument();
    fireEvent.click(freshnessToggle);
    expect(screen.getByText('DE')).toBeVisible();
  });

  it('says when a queued job sits on a queue no worker reads', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      jobs: [{ ...OPERATIONS_PAYLOAD.jobs[0], queue: 'data_fetch_jp', market: 'JP', wait_reason: 'no_worker_for_queue' }],
      queues: [
        { queue: 'data_fetch_jp', depth: 1, oldest_age_seconds: null, consumers: 0 },
        { queue: 'data_fetch_kr', depth: 0, oldest_age_seconds: null, consumers: 0 },
        { queue: 'user_scans_us', depth: 0, oldest_age_seconds: null, consumers: 1 },
      ],
    });

    renderPage('jobs');

    expect(await screen.findByText(/No responding worker reads data_fetch_jp\. Start one, or cancel this job\./)).toBeInTheDocument();
    expect(screen.queryByText('no_worker_for_queue')).not.toBeInTheDocument();
    // Only a queue holding work is flagged; an idle unserved queue is just 0.
    const jpRow = screen.getAllByRole('row').find((row) => within(row).queryByText('data_fetch_jp', { exact: true }) && within(row).queryByText('No worker'));
    expect(jpRow).toBeTruthy();
    expect(screen.getAllByText('No worker')).toHaveLength(1);
  });

  it('shows an unknown worker count as a dash, not as unserved', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      queues: [{ queue: 'data_fetch_hk', depth: 1, oldest_age_seconds: 45, consumers: null }],
    });

    renderPage('jobs');

    expect(await screen.findAllByText('data_fetch_hk', { selector: 'td' })).toHaveLength(2);
    expect(screen.queryByText('No worker')).not.toBeInTheDocument();
    const queueRow = screen.getByRole('row', { name: /^data_fetch_hk 1 45s/ });
    expect(within(queueRow).getAllByRole('cell').at(-1)).toHaveTextContent(/^—$/);
  });

  it('falls back to the pending state when determinate jobs have unusable totals', async () => {
    fetchOperationsJobs.mockResolvedValue({
      ...OPERATIONS_PAYLOAD,
      jobs: [
        {
          task_id: 'task-fetch-hk',
          task_name: 'app.tasks.cache_tasks.smart_refresh_cache',
          queue: 'data_fetch_hk',
          market: 'HK',
          state: 'running',
          worker: 'datafetch-global@host',
          age_seconds: 45,
          wait_reason: null,
          heartbeat_lag_seconds: 5,
          cancel_strategy: 'unsupported',
          progress_mode: 'determinate',
          percent: null,
          current: 0,
          total: 0,
          message: 'Batch sizing pending',
        },
      ],
    });

    renderPage('jobs');

    expect(await screen.findByText('Batch sizing pending')).toBeInTheDocument();
    expect(screen.queryByText(/0%/)).not.toBeInTheDocument();
  });

  it('shows exposure research only when the themes feature is enabled', async () => {
    renderPage('exposure');
    expect(await screen.findByText('Company exposure research (shadow)')).toBeInTheDocument();
  });

  it('hides exposure research when its routes are not registered', async () => {
    runtimeState.features = { themes: false };
    renderPage();
    expect(await screen.findByText('Batch 3/5 · refreshing prices')).toBeInTheDocument();
    expect(screen.queryByText('Company exposure research (shadow)')).not.toBeInTheDocument();
  });

  it('lists derived stages and features that have not published (#393)', async () => {
    getBootstrapStatus.mockResolvedValue({
      market_stages: {
        US: { breadth: 'missing', exposure: 'ready', groups: 'missing' },
        HK: { breadth: 'ready', exposure: 'ready', groups: 'ready' },
      },
      features: { cot: 'missing', options: 'disabled', social: 'missing' },
    });
    renderPage();

    expect(await screen.findByText('Not yet published')).toBeInTheDocument();
    expect(screen.getByText('US: breadth, groups')).toBeInTheDocument();
    expect(screen.getByText('Features: cot, social')).toBeInTheDocument();
    const alert = screen.getByText('Not yet published').closest('[role="status"]');
    expect(alert).not.toHaveTextContent('HK');
    expect(alert).not.toHaveTextContent('options');
  });

  it('shows no publication warning when everything enabled has published', async () => {
    renderPage();
    expect(await screen.findByText('Batch 3/5 · refreshing prices')).toBeInTheDocument();
    await waitFor(() => expect(getBootstrapStatus).toHaveBeenCalled());
    expect(screen.queryByText('Not yet published')).not.toBeInTheDocument();
  });

  it('says when publication status cannot be loaded instead of looking complete', async () => {
    getBootstrapStatus.mockRejectedValue(new Error('boom'));
    renderPage();
    expect(await screen.findByText('Failed to load publication status.')).toBeInTheDocument();
  });
});
