import { useState, useEffect, useRef, useCallback } from 'react';

/**
 * Custom hook for keyboard-based chart navigation
 *
 * Uses a ref for the symbols array to ensure goNext/goPrevious always
 * reference the latest symbol list, avoiding stale-closure issues when
 * the list changes (e.g. after a sort change).
 *
 * @param {Array<string>} symbols - Complete list of symbols to navigate through
 * @param {string} initialSymbol - Symbol to start with
 * @param {boolean} isOpen - Whether the modal is currently open
 * @returns {Object} Navigation state and functions
 */
export const useChartNavigation = (symbols, initialSymbol, isOpen) => {
  // The symbol the user stepped to, tagged with the symbol the modal opened
  // on. Holding a symbol rather than an index keeps the view on it when the
  // list is swapped (page rows for the full filtered list, a re-sort) or
  // shrinks; the index is always derived from the list in hand. Until the
  // user steps, the modal shows initialSymbol, never symbols[0].
  const [stepped, setStepped] = useState(null);

  const currentSymbol = isOpen
    ? (stepped?.from === initialSymbol ? stepped.symbol : initialSymbol) || null
    : null;
  const currentIndex = Math.max(0, symbols ? symbols.indexOf(currentSymbol) : -1);

  // Callbacks read the latest values through refs, so they stay stable.
  const latestRef = useRef(null);
  latestRef.current = { symbols, currentSymbol, initialSymbol };

  // A new open starts from its own symbol.
  useEffect(() => {
    if (!isOpen) setStepped(null);
  }, [isOpen]);

  // pick(index of the current symbol or -1, list length) -> target index.
  const stepTo = useCallback((pick) => {
    const { symbols: syms, currentSymbol: current, initialSymbol: from } = latestRef.current;
    if (!syms?.length) return;
    const symbol = syms[pick(syms.indexOf(current), syms.length)];
    if (symbol) setStepped({ from, symbol });
  }, []);

  const goNext = useCallback(() => stepTo((i, n) => (i + 1) % n), [stepTo]);
  const goPrevious = useCallback(() => stepTo((i, n) => (i <= 0 ? n - 1 : i - 1)), [stepTo]);
  const goToIndex = useCallback((target) => stepTo(() => target), [stepTo]);

  return {
    currentIndex,
    currentSymbol,
    totalCount: symbols ? symbols.length : 0,
    goNext,
    goPrevious,
    goToIndex,
  };
};
