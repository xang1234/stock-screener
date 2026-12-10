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
  // null until the open symbol is found in the list. The symbol is derived
  // from it, so the first open render shows initialSymbol, never symbols[0]
  // (which used to fetch the first row's chart data on every open).
  const [index, setIndex] = useState(null);

  // Keep a ref to the latest symbols array so callbacks never use stale data
  const symbolsRef = useRef(symbols);
  symbolsRef.current = symbols;

  // Locate the open symbol once the list loads or changes; forget it on close.
  useEffect(() => {
    if (!isOpen) {
      setIndex(null);
      return;
    }
    const found = symbols?.length && initialSymbol ? symbols.indexOf(initialSymbol) : -1;
    if (found >= 0) {
      setIndex(found);
    }
  }, [symbols, initialSymbol, isOpen]);

  const currentSymbol = isOpen
    ? (index != null && symbols?.[index]) || initialSymbol || null
    : null;
  const currentIndex = index ?? Math.max(0, symbols?.indexOf(currentSymbol) ?? 0);

  // Stable callbacks that always read from the ref
  const goNext = useCallback(() => {
    const syms = symbolsRef.current;
    if (!syms || syms.length === 0) return;
    setIndex((prev) => ((prev ?? 0) < syms.length - 1 ? (prev ?? 0) + 1 : 0));
  }, []);

  const goPrevious = useCallback(() => {
    const syms = symbolsRef.current;
    if (!syms || syms.length === 0) return;
    setIndex((prev) => ((prev ?? 0) > 0 ? prev - 1 : syms.length - 1));
  }, []);

  const goToIndex = useCallback((target) => {
    const syms = symbolsRef.current;
    if (!syms || syms.length === 0) return;
    if (target >= 0 && target < syms.length) {
      setIndex(target);
    }
  }, []);

  return {
    currentIndex,
    currentSymbol,
    totalCount: symbols ? symbols.length : 0,
    goNext,
    goPrevious,
    goToIndex,
  };
};
