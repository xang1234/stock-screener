import { MAX_CUSTOM_UNIVERSE_SYMBOLS } from '../../scan/constants';
import { normalizeScanSymbol } from '../../scan/universeSelection';

// The only directness value the taxonomy documents (constituent exposures
// keep the claim's `directness` in their payload; theme_research.py).
const DIRECT = 'direct';

/** A row of theme.exposures: one security, or one exposure no security matched. */
export const companyKey = (group) => group.security_id ?? `exposure:${group.exposures[0]?.exposure_id}`;

export const isDirect = (group) => group.exposures.some((row) => row.directness === DIRECT);

export const symbolOf = (group) => normalizeScanSymbol(group.canonical_symbol);

const IN_SCOPE = {
  all: () => true,
  direct: isDirect,
  selected: (group, selectedKeys) => selectedKeys.has(companyKey(group)),
};

/**
 * The single-market symbol list a scope hands to Scan or a watchlist, with
 * every company it leaves out counted once, and what blocks the hand-off:
 * no_market, empty, or too_many (over Scan's custom universe limit).
 */
export function preflightCompanies(groups, { scope, selectedKeys, market, enabledMarkets }) {
  const target = enabledMarkets.includes(market) ? market : null;
  const symbols = new Set();
  const excluded = { otherMarket: 0, disabledMarket: 0, invalidSymbol: 0 };
  let included = 0;
  for (const group of groups.filter((row) => IN_SCOPE[scope](row, selectedKeys))) {
    const symbol = symbolOf(group);
    if (!symbol) excluded.invalidSymbol += 1;
    else if (!enabledMarkets.includes(group.market)) excluded.disabledMarket += 1;
    else if (group.market !== target) excluded.otherMarket += 1;
    else {
      included += 1;
      symbols.add(symbol);
    }
  }
  let blocker = null;
  if (!target) blocker = 'no_market';
  else if (symbols.size === 0) blocker = 'empty';
  else if (symbols.size > MAX_CUSTOM_UNIVERSE_SYMBOLS) blocker = 'too_many';
  return { symbols: [...symbols], excluded, merged: included - symbols.size, blocker };
}

/** Each market the theme's companies list in, most companies first. */
export function companyMarkets(groups, enabledMarkets) {
  const counts = new Map();
  for (const { market } of groups) {
    if (market) counts.set(market, (counts.get(market) ?? 0) + 1);
  }
  return [...counts]
    .map(([market, count]) => ({ market, count, enabled: enabledMarkets.includes(market) }))
    .sort((left, right) => right.count - left.count || left.market.localeCompare(right.market));
}

export function defaultMarket(markets, preferred) {
  const enabled = markets.filter((row) => row.enabled);
  return (enabled.find((row) => row.market === preferred) ?? enabled[0])?.market ?? null;
}
