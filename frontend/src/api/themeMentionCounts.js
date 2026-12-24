import apiClient from './client';

export const getMentionCountsStatus = async () => {
  const response = await apiClient.get('/v1/theme-mention-counts/status');
  return response.data;
};

export const getMentionCounts = async (symbols) => {
  const response = await apiClient.get('/v1/theme-mention-counts', {
    params: { symbols: symbols.join(',') },
    timeout: 120000,
  });
  return response.data;
};
