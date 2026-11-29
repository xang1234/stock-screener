import apiClient from './client';

export const getValidationOverview = async (sourceKind = 'scan_pick', lookbackDays = 90, market = 'US') => {
  const response = await apiClient.get('/v1/validation/overview', {
    params: {
      source_kind: sourceKind,
      lookback_days: lookbackDays,
      market,
    },
  });
  return response.data;
};

export const getFactorAttribution = async (sourceKind, market, horizon) => {
  const response = await apiClient.get('/v1/validation/factor-attribution', {
    params: { source_kind: sourceKind, market, horizon },
  });
  return response.data;
};
