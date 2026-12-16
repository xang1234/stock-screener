import { formatReturn, formatShare, formatSpread, reasonText } from './marketContextModel';

export const HISTORY_WINDOWS = [21, 63, 126, 252];
export const DEFAULT_HISTORY_WINDOW = 63;

const finite = (value) => typeof value === 'number' && Number.isFinite(value);
const formatIndex = (value) => (finite(value) ? value.toFixed(1) : '—');
const plural = (count, one, many = `${one}s`) => `${count} ${count === 1 ? one : many}`;
const lower = (code) => reasonText(code).toLowerCase();

const lineKeys = (series, value, base, prefix) => {
  const bases = [...new Set(series.filter((point) => finite(point[value])).map((point) => point[base]))];
  return new Map(bases.map((date, index) => [date, `${prefix}_${index}`]));
};

/**
 * Chart rows with one line per index base. A chain that restarts at 100 gets a
 * new line instead of joining its old level, and a session without a value
 * leaves its line's key unset so the line breaks there.
 */
export function historyChart(series) {
  const basket = lineKeys(series, 'basket_index', 'index_base_date', 'basket');
  const benchmark = lineKeys(series, 'benchmark_index', 'benchmark_index_base_date', 'benchmark');
  const rows = series.map((point) => {
    const row = { session_date: point.session_date };
    if (finite(point.basket_index)) row[basket.get(point.index_base_date)] = point.basket_index;
    if (finite(point.benchmark_index)) row[benchmark.get(point.benchmark_index_base_date)] = point.benchmark_index;
    return row;
  });
  return {
    rows,
    basketLines: [...basket.values()],
    benchmarkLines: [...benchmark.values()],
    rebalances: series.filter((point) => point.rebalanced).map((point) => point.session_date),
  };
}

export function indexBasis(series, symbol) {
  const bases = [...new Set(series.map((point) => point.index_base_date).filter(Boolean))];
  if (!bases.length) return 'No basket value in this window.';
  const benchmarkOf = (base) => series.find(
    (point) => point.index_base_date === base && point.benchmark_index_base_date,
  )?.benchmark_index_base_date;
  const [first, ...restarts] = bases;
  const firstBench = benchmarkOf(first);
  let basis = `Basket indexed to 100 on ${first}; ${symbol} has no close to index from.`;
  if (firstBench === first) basis = `Basket and ${symbol} indexed to 100 on ${first}.`;
  else if (firstBench) basis = `Basket indexed to 100 on ${first}; ${symbol} on ${firstBench}, its first close after that.`;
  if (!restarts.length) return basis;
  const restartLabels = restarts.map((base) => {
    const bench = benchmarkOf(base);
    if (!bench) return `${base} (${symbol} has no close to index from)`;
    return bench === base ? base : `${base} (${symbol} on ${bench})`;
  });
  return `${basis} The chain restarted at 100 on ${restartLabels.join(', ')}.`;
}

export function gapText(series) {
  const gaps = series.filter((point) => !finite(point.basket_index));
  if (!gaps.length) return null;
  const reasons = [...new Set(gaps.map((point) => lower(point.reason)))].join(', ');
  return `${plural(gaps.length, 'session')} without a basket value (${reasons}); the line breaks there.`;
}

export function historyTable(series) {
  let base = null;
  return series.map((point) => {
    const notes = point.rebalanced ? ['Rebalanced'] : [];
    if (!finite(point.basket_index)) {
      notes.push(`Gap: ${lower(point.reason)}`);
    } else {
      if (base && point.index_base_date !== base) notes.push('Restarted at 100');
      base = point.index_base_date;
    }
    return {
      date: point.session_date,
      basket: formatIndex(point.basket_index),
      benchmark: formatIndex(point.benchmark_index),
      priced: `${point.priced_count} of ${point.eligible_count}`,
      note: notes.join(' · '),
    };
  });
}

export function latestReturns(latest, symbol) {
  return Object.entries(latest.returns)
    .sort(([a], [b]) => Number(a) - Number(b))
    .map(([sessions, horizon]) => {
      const basket = formatReturn(horizon.basket_return);
      const benchmark = formatReturn(horizon.benchmark_return);
      const relative = formatSpread(horizon.relative_return);
      const top = formatShare(horizon.top_contributor_share);
      return {
        sessions,
        window: `${sessions} sessions · ${horizon.start_date
          ? `${horizon.start_date} to ${latest.session_date}`
          : reasonText(horizon.reason ?? horizon.benchmark_reason)}`,
        relative: relative ? `${relative} vs ${symbol}` : reasonText(horizon.reason ?? horizon.benchmark_reason),
        detail: basket || benchmark
          ? `Basket ${basket ?? lower(horizon.reason)} · ${symbol} ${benchmark ?? lower(horizon.benchmark_reason)}`
          : null,
        top: top
          ? `Top contributor ${top} of absolute contributions`
          : `Top contributor share unavailable: ${lower(horizon.top_contributor_reason)}`,
      };
    });
}

export function breadthChangeCells(change) {
  const held = finite(change.eligible_count) ? `${change.valid_count} of ${change.eligible_count} names held both days` : null;
  const turnover = finite(change.added_count)
    ? `${change.added_count} added, ${change.removed_count} removed`
    : 'Turnover unknown';
  return {
    value: formatSpread(change.value) ?? reasonText(change.reason),
    detail: [held, turnover].filter(Boolean).join(' · '),
  };
}

export function scanCoverage(latest) {
  const rated = latest.breadth.median_rs;
  return latest.scan_id
    ? `${rated.valid_count} of ${rated.eligible_count} with an RS rating`
    : reasonText(rated.reason);
}
