import { beforeEach, describe, expect, it, vi } from 'vitest';

import apiClient from './client';
import {
  getEconomicTaxonomyReview,
  getEconomicThemeCompanies,
  getEconomicThemeExposures,
  getEconomicThemeMarketConfirmation,
  getEconomicThemeResearch,
  getEconomicThemeResearchDetail,
} from './economicThemes';

vi.mock('./client', () => ({ default: { get: vi.fn(), post: vi.fn() } }));

describe('Economic Theme API', () => {
  beforeEach(() => vi.clearAllMocks());

  it('reads the current generation when no generation is supplied', async () => {
    apiClient.get.mockResolvedValue({ data: {} });

    await getEconomicThemeResearch();
    await getEconomicTaxonomyReview();

    expect(apiClient.get.mock.calls).toEqual([
      ['/v1/economic-themes', { params: { research: true } }],
      ['/v1/economic-taxonomy/review', { params: {} }],
    ]);
  });

  it('pins research and review requests to one generation', async () => {
    apiClient.get.mockResolvedValue({ data: {} });

    await getEconomicThemeResearch({ generationId: 'generation-1' });
    await getEconomicThemeResearchDetail('theme/1', { generationId: 'generation-1' });
    await getEconomicTaxonomyReview({ generationId: 'generation-1' });

    expect(apiClient.get.mock.calls).toEqual([
      ['/v1/economic-themes', {
        params: { generation_id: 'generation-1', research: true },
      }],
      ['/v1/economic-themes/theme%2F1', {
        params: { generation_id: 'generation-1', research: true },
      }],
      ['/v1/economic-taxonomy/review', {
        params: { generation_id: 'generation-1' },
      }],
    ]);
  });

  it.each([
    ['companies', getEconomicThemeCompanies],
    ['market-confirmation', getEconomicThemeMarketConfirmation],
  ])('reads a theme\'s %s in one market, pinned only when asked', async (path, read) => {
    apiClient.get.mockResolvedValue({ data: { market: 'HK' } });

    await expect(read('theme/1', { market: 'HK' })).resolves.toEqual({ market: 'HK' });
    await read('theme/1', { market: 'US', generationId: 'generation-1', scanId: 'scan 7' });

    expect(apiClient.get.mock.calls).toEqual([
      [`/v1/economic-themes/theme%2F1/${path}`, { params: { market: 'HK' } }],
      [`/v1/economic-themes/theme%2F1/${path}`, {
        params: { market: 'US', generation_id: 'generation-1', scan_id: 'scan 7' },
      }],
    ]);
  });

  it('looks up a page of symbols in one request', async () => {
    apiClient.post.mockResolvedValue({ data: { exposures_by_symbol: {} } });

    await expect(getEconomicThemeExposures(['0700.HK', 'MU'])).resolves.toEqual({ exposures_by_symbol: {} });

    expect(apiClient.post.mock.calls).toEqual([
      ['/v1/economic-themes/exposures', { symbols: ['0700.HK', 'MU'] }],
    ]);
  });
});
