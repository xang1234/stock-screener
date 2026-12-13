import { describe, expect, it } from 'vitest';
import { companyMarkets, defaultMarket, preflightCompanies } from './companyActionModel';

const company = (id, symbol, market, directness = null) => ({
  security_id: id,
  canonical_symbol: symbol,
  market,
  exposures: [{ exposure_id: `e${id}`, exposure_kind: 'constituent', exposure_strength: null, directness }],
});
const hkCompanies = (count) => Array.from(
  { length: count },
  (_, index) => company(index + 1, `${String(index).padStart(4, '0')}.HK`, 'HK'),
);
const preflight = (groups, options = {}) => preflightCompanies(groups, {
  scope: 'all', selectedKeys: new Set(), market: 'HK', enabledMarkets: ['HK', 'US'], ...options,
});

describe('preflightCompanies', () => {
  it.each([
    [0, 'empty'],
    [1, null],
    [2000, null],
    [2001, 'too_many'],
  ])('counts %i symbols exactly and blocks with %j', (count, blocker) => {
    const result = preflight(hkCompanies(count));

    expect(result.symbols).toHaveLength(count);
    expect(result.blocker).toBe(blocker);
  });

  it('keeps one symbol per security, merges duplicate listings, and explains every exclusion', () => {
    const tencent = company(7, '0700.HK', 'HK');
    tencent.exposures.push({ exposure_id: 'e7b', exposure_kind: 'supplier', directness: 'direct' });
    const groups = [
      tencent,
      company(17, '0700.hk', 'HK'),
      company(8, 'MU', 'US'),
      company(9, '7203.T', 'JP'),
      company(10, 'BAD SYMBOL', 'HK'),
      { security_id: null, canonical_symbol: null, market: null, exposures: [{ exposure_id: 'e11' }] },
    ];

    expect(preflight(groups)).toEqual({
      symbols: ['0700.HK'],
      excluded: { otherMarket: 1, disabledMarket: 1, invalidSymbol: 2 },
      merged: 1,
      blocker: null,
    });
  });

  it('narrows to companies with an exposure published as direct', () => {
    const groups = [company(1, '0700.HK', 'HK', 'direct'), company(2, '9988.HK', 'HK', 'indirect'), company(3, '0005.HK', 'HK')];

    expect(preflight(groups, { scope: 'direct' }).symbols).toEqual(['0700.HK']);
  });

  it('narrows to the selected securities', () => {
    const groups = hkCompanies(3);

    expect(preflight(groups, { scope: 'selected', selectedKeys: new Set([1, 3]) }).symbols)
      .toEqual(['0000.HK', '0002.HK']);
    expect(preflight(groups, { scope: 'selected' }).blocker).toBe('empty');
  });

  it('needs a market the runtime enabled', () => {
    expect(preflight(hkCompanies(2), { market: null }).blocker).toBe('no_market');
    expect(preflight(hkCompanies(2), { enabledMarkets: ['US'] })).toMatchObject({
      symbols: [],
      excluded: { disabledMarket: 2 },
      blocker: 'no_market',
    });
  });
});

describe('company markets', () => {
  const groups = [
    company(1, 'MU', 'US'),
    company(2, '0700.HK', 'HK'),
    company(3, '9988.HK', 'HK'),
    company(4, '7203.T', 'JP'),
    company(5, null, null),
  ];

  it('lists each market with its companies, flagging those the runtime did not enable', () => {
    expect(companyMarkets(groups, ['US', 'HK'])).toEqual([
      { market: 'HK', count: 2, enabled: true },
      { market: 'JP', count: 1, enabled: false },
      { market: 'US', count: 1, enabled: true },
    ]);
  });

  it('defaults to the preferred enabled market, else the enabled one with most companies', () => {
    const markets = companyMarkets(groups, ['US', 'HK']);

    expect(defaultMarket(markets, 'US')).toBe('US');
    expect(defaultMarket(markets, 'JP')).toBe('HK');
    expect(defaultMarket(markets, 'JP', 'US')).toBe('US');
    expect(defaultMarket(markets, null, 'KR')).toBe('HK');
    expect(defaultMarket(companyMarkets(groups, ['KR']), 'KR')).toBeNull();
  });
});
