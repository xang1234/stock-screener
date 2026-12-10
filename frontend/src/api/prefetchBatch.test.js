import { QueryClient } from '@tanstack/react-query';
import apiClient from './client';
import { prefetchPriceHistoryBatch } from './priceHistory';
import { prefetchFundamentalsBatch } from './stocks';

vi.mock('./client', () => ({ default: { post: vi.fn() } }));

const deferred = () => {
  let resolve;
  let reject;
  const promise = new Promise((res, rej) => { resolve = res; reject = rej; });
  return { promise, resolve, reject };
};
const postedSymbols = () => apiClient.post.mock.calls.map(([, body]) => body.symbols);

describe.each([
  ['price history', (qc, symbols) => prefetchPriceHistoryBatch(qc, symbols, '6mo')],
  ['fundamentals', prefetchFundamentalsBatch],
])('%s batch prefetch', (_name, prefetch) => {
  beforeEach(() => vi.clearAllMocks());

  it('skips symbols an earlier batch is still fetching, until it settles', async () => {
    const qc = new QueryClient();
    const first = deferred();
    apiClient.post.mockReturnValueOnce(first.promise).mockResolvedValue({ data: { data: {} } });

    const pending = prefetch(qc, ['A', 'B']);
    await prefetch(qc, ['B', 'C']);
    first.reject(new Error('boom'));
    await pending;
    await prefetch(qc, ['A', 'B']);

    expect(postedSymbols()).toEqual([['A', 'B'], ['C'], ['A', 'B']]);
  });
});
