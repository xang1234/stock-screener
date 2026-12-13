import apiClient from './client';

const generationParams = (generationId) => (
  generationId ? { generation_id: generationId } : {}
);

// Research views (research=true). The list carries rankings, cohorts and counts;
// the detail adds exposures, signals, developments and relationships, and
// resolves a merged ID to its target.
export const getEconomicThemeResearch = async ({ generationId } = {}) => {
  const response = await apiClient.get('/v1/economic-themes', {
    params: { ...generationParams(generationId), research: true },
  });
  return response.data;
};

export const getEconomicThemeResearchDetail = async (
  economicThemeId,
  { generationId } = {},
) => {
  const response = await apiClient.get(
    `/v1/economic-themes/${encodeURIComponent(economicThemeId)}`,
    { params: { ...generationParams(generationId), research: true } },
  );
  return response.data;
};

// Live themes of the current publication for each symbol, as sent. Empty
// unless the response's authority_mode is economic.
export const getEconomicThemeExposures = async (symbols) => {
  const response = await apiClient.post('/v1/economic-themes/exposures', { symbols });
  return response.data;
};

export const getEconomicTaxonomyReview = async ({ generationId } = {}) => {
  const response = await apiClient.get('/v1/economic-taxonomy/review', {
    params: generationParams(generationId),
  });
  return response.data;
};
