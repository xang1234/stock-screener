import { useEffect, useRef } from 'react';
import { useQueryClient } from '@tanstack/react-query';

// A hidden panel stops polling. When it is shown again, refresh what it polls
// right away instead of showing data from before it hid for a full interval.
// `type: 'active'` skips queries whose inputs are missing (disabled).
export function useRefetchWhenShown(isActive, queryKeys) {
  const queryClient = useQueryClient();
  const wasActive = useRef(isActive);
  useEffect(() => {
    if (isActive && !wasActive.current) {
      queryKeys.forEach((queryKey) => queryClient.refetchQueries({ queryKey, type: 'active' }));
    }
    wasActive.current = isActive;
  });
}
