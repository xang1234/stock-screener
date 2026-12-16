import apiClient from './client';

const generationParams = (generationId) => (
  generationId ? { generation_id: generationId } : {}
);

// Research views (research=true). The list carries rankings, cohorts and counts,
// plus a price summary for `market` (the primary market when omitted); the
// detail adds exposures, signals, developments and relationships, and resolves
// a merged ID to its target.
export const getEconomicThemeResearch = async ({ generationId, market } = {}) => {
  const response = await apiClient.get('/v1/economic-themes', {
    params: { ...generationParams(generationId), ...(market ? { market } : {}), research: true },
  });
  return response.data;
};

export const getEconomicThemeHistory = async (economicThemeId, { days, asOf, cursor, limit } = {}) => {
  const params = { days, as_of: asOf, cursor, limit };
  const response = await apiClient.get(
    `/v1/economic-themes/${encodeURIComponent(economicThemeId)}/history`,
    { params: Object.fromEntries(Object.entries(params).filter(([, value]) => value != null)) },
  );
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

// One public batch of cited per-theme changes in `market`, grouped by session.
// Callers filter it to their follows, so no follow leaves the browser.
export const getEconomicThemeBriefing = async ({ market, days, asOf }) => {
  const params = { market, days, as_of: asOf };
  const response = await apiClient.get('/v1/economic-themes/briefing', {
    params: Object.fromEntries(Object.entries(params).filter(([, value]) => value != null)),
  });
  return response.data;
};

export const getEconomicTaxonomyReview = async ({ generationId } = {}) => {
  const response = await apiClient.get('/v1/economic-taxonomy/review', {
    params: generationParams(generationId),
  });
  return response.data;
};
