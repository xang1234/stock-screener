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

// One market's read of a theme against a completed scan: the latest scan for
// that market unless scanId pins one. Neither read starts a scan.
const marketRead = (path) => async (economicThemeId, { market, generationId, scanId } = {}) => {
  const response = await apiClient.get(
    `/v1/economic-themes/${encodeURIComponent(economicThemeId)}/${path}`,
    { params: { market, ...generationParams(generationId), ...(scanId ? { scan_id: scanId } : {}) } },
  );
  return response.data;
};

export const getEconomicThemeCompanies = marketRead('companies');

export const getEconomicThemeMarketConfirmation = marketRead('market-confirmation');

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
