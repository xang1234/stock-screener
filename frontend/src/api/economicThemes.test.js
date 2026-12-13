import { beforeEach, describe, expect, it, vi } from 'vitest';

import apiClient from './client';
import {
  getEconomicTaxonomyReview,
  getEconomicThemeExposures,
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

  it('looks up a page of symbols in one request', async () => {
    apiClient.post.mockResolvedValue({ data: { exposures_by_symbol: {} } });

    await expect(getEconomicThemeExposures(['0700.HK', 'MU'])).resolves.toEqual({ exposures_by_symbol: {} });

    expect(apiClient.post.mock.calls).toEqual([
      ['/v1/economic-themes/exposures', { symbols: ['0700.HK', 'MU'] }],
    ]);
  });
});
