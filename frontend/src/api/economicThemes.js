import apiClient from './client';

const generationParams = (generationId) => (
  generationId ? { generation_id: generationId } : {}
);

const definedParams = (params) => Object.fromEntries(Object.entries(params).filter(([, value]) => value != null));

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
  const response = await apiClient.get(
    `/v1/economic-themes/${encodeURIComponent(economicThemeId)}/history`,
    { params: definedParams({ days, as_of: asOf, cursor, limit }) },
  );
  return response.data;
};

// The chained point-in-time basket for one market: the last `days` sessions
// completed by `asOf`, capped before the release after a pinned generation.
export const getEconomicThemeMarketHistory = async (
  economicThemeId,
  { market, days, generationId, asOf } = {},
) => {
  const response = await apiClient.get(
    `/v1/economic-themes/${encodeURIComponent(economicThemeId)}/market-history`,
    { params: definedParams({ market, days, as_of: asOf, generation_id: generationId }) },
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

// Every theme's 7- and 28-day channel changes and trails, pinned to one
// publication, with the cached basket's market strength kept separate.
export const getEconomicThemeRotation = async ({ market, generationId, asOf } = {}) => {
  const response = await apiClient.get('/v1/economic-themes/rotation', {
    params: { market, ...generationParams(generationId), ...(asOf ? { as_of: asOf } : {}) },
  });
  return response.data;
};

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
