import { render, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import ThemeMentionCounts from './ThemeMentionCounts';

const api = vi.hoisted(() => ({
  getMentionCountsStatus: vi.fn(),
  getMentionCounts: vi.fn(),
}));
vi.mock('../../../api/themeMentionCounts', () => api);

// Seven days that end the day before yesterday, as delayed data does.
const DATES = Array.from({ length: 7 }, (_, index) => {
  const day = new Date();
  day.setUTCDate(day.getUTCDate() - (8 - index));
  return day.toISOString().slice(0, 10);
});

const renderCard = () => render(
  <QueryClientProvider client={new QueryClient()}>
    <ThemeMentionCounts symbols={['NVDA', 'AMD', 'NVDA']} />
  </QueryClientProvider>,
);

describe('ThemeMentionCounts', () => {
  beforeEach(() => {
    vi.resetAllMocks();
    api.getMentionCountsStatus.mockResolvedValue({ enabled: true });
  });

  it('renders nothing without a key', async () => {
    api.getMentionCountsStatus.mockResolvedValue({ enabled: false });

    const { container } = renderCard();

    await waitFor(() => expect(api.getMentionCountsStatus).toHaveBeenCalled());
    expect(container).toBeEmptyDOMElement();
  });

  it('loads on request and shows each day, the total and the sentiment', async () => {
    api.getMentionCounts.mockResolvedValue({
      enabled: true,
      error: null,
      omitted: [],
      tickers: [
        {
          symbol: 'NVDA',
          has_data: true,
          mentions: DATES.map((date, index) => ({ date, value: 11 + index })),
          total_mentions: 98,
          sentiment: null,
          sentiment_days: 0,
        },
        { symbol: 'AMD', has_data: false, mentions: [], total_mentions: null, sentiment: null, sentiment_days: 0 },
      ],
    });

    renderCard();
    const button = await screen.findByRole('button', { name: 'Load mention counts' });
    expect(api.getMentionCounts).not.toHaveBeenCalled();
    await userEvent.click(button);

    expect(await screen.findByText('98')).toBeInTheDocument();
    expect(api.getMentionCounts).toHaveBeenCalledWith(['NVDA', 'AMD']);
    DATES.forEach((date) => expect(screen.getByText(date.slice(5))).toBeInTheDocument());
    expect(screen.getByText('No data')).toBeInTheDocument();
    // A missing sentiment is a dash, not 0.
    expect(screen.getByRole('row', { name: /NVDA/ })).toHaveTextContent(/98-$/);
  });
});
