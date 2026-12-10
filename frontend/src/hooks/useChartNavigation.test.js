import { act, renderHook } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { useChartNavigation } from './useChartNavigation';

const SYMBOLS = ['A', 'B', 'C'];

describe('useChartNavigation', () => {
  // The lazy modal wrappers mount the modal already open.
  it('opens on the clicked symbol without passing through the first one', () => {
    const seen = [];
    const { result } = renderHook(() => {
      const nav = useChartNavigation(SYMBOLS, 'C', true);
      seen.push(nav.currentSymbol);
      return nav;
    });

    expect(seen).not.toContain('A');
    expect(result.current).toMatchObject({ currentSymbol: 'C', currentIndex: 2, totalCount: 3 });
  });

  it('steps with wrap-around and resets on close', () => {
    const { result, rerender } = renderHook(
      ({ open }) => useChartNavigation(SYMBOLS, 'B', open),
      { initialProps: { open: true } },
    );

    act(() => result.current.goNext());
    expect(result.current).toMatchObject({ currentSymbol: 'C', currentIndex: 2 });
    act(() => result.current.goNext());
    expect(result.current).toMatchObject({ currentSymbol: 'A', currentIndex: 0 });
    act(() => result.current.goPrevious());
    expect(result.current.currentSymbol).toBe('C');

    rerender({ open: false });
    expect(result.current.currentSymbol).toBeNull();
    rerender({ open: true });
    expect(result.current.currentSymbol).toBe('B');
  });

  it('shows the open symbol before the list has loaded', () => {
    const { result } = renderHook(() => useChartNavigation(null, 'NVDA', true));

    expect(result.current).toMatchObject({ currentSymbol: 'NVDA', currentIndex: 0, totalCount: 0 });
  });
});
