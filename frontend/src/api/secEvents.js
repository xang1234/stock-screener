import apiClient from './client';

export const getStockSecEvents = async (symbol, params) => {
  const response = await apiClient.get(`/v1/stocks/${encodeURIComponent(symbol)}/sec-events`, { params });
  return response.data;
};

export const refreshStockSecEvents = async (symbol) => {
  const response = await apiClient.post(`/v1/stocks/${encodeURIComponent(symbol)}/sec-events/refresh`);
  return response.data;
};
