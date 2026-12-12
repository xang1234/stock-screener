import { describe, expect, it, vi } from 'vitest';

import apiClient from './client';
import { postThemeEvents } from './telemetry';

vi.mock('./client', () => ({ default: { post: vi.fn() } }));

describe('postThemeEvents', () => {
  it('posts one batch without an /api prefix and returns the receipt', async () => {
    apiClient.post.mockResolvedValue({ data: { status: 'stored', stored: 1, duplicates: 0 } });
    const events = [{ event: 'entry' }];

    await expect(postThemeEvents(events)).resolves.toEqual({
      status: 'stored', stored: 1, duplicates: 0,
    });
    expect(apiClient.post).toHaveBeenCalledWith('/v1/telemetry/theme-events', { events });
  });
});
