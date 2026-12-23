import apiClient from './client';

export const getStockShortInterest = async (symbol, params) => {
  const response = await apiClient.get(`/v1/stocks/${encodeURIComponent(symbol)}/short-interest`, { params });
  return response.data;
};

export const refreshStockShortInterest = async (symbol) => {
  const response = await apiClient.post(`/v1/stocks/${encodeURIComponent(symbol)}/short-interest/refresh`);
  return response.data;
};
