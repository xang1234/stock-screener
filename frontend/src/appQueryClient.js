import { QueryClient } from '@tanstack/react-query';

// Shared by the live App and the static-site entry so both run one query policy.
export function createAppQueryClient() {
  return new QueryClient({
    defaultOptions: {
      queries: {
        refetchOnWindowFocus: false,
        // Retry transient (network / 5xx) failures once; 4xx responses are
        // deterministic, so retrying them only doubles the failed requests.
        retry: (failureCount, error) => {
          const status = error?.response?.status;
          if (status != null && status >= 400 && status < 500) {
            return false;
          }
          return failureCount < 1;
        },
        refetchIntervalInBackground: false,
        staleTime: 5 * 60 * 1000, // 5 minutes - data considered fresh
        gcTime: 30 * 60 * 1000, // 30 minutes - keep in cache (was cacheTime in v4)
        // No global keep-previous-data placeholder: most queries here are keyed
        // by market/entity, where carrying the previous key's data across a
        // switch displays wrong data under the new label (and once poisoned a
        // bootstrap-seeded cache). Queries that benefit from previous data
        // (e.g. paginated tables) opt in explicitly.
      },
    },
  });
}
