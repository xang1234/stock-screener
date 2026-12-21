import apiClient from './client';

export const getWeeklyEarningsCalendar = async (params) => {
  const response = await apiClient.get('/v1/earnings-calendar/weekly', { params });
  return response.data;
};
