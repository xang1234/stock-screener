import { useMemo } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { getEconomicThemeExposures } from '../../../api/economicThemes';
import { useIsMobileShell } from '../../../components/Layout/shellNav';
import EconomicThemeChips from './EconomicThemeChips';

/**
 * The Economic Themes cell for a page of scan rows: one batch lookup per
 * page, apart from the rows' legacy market_themes. A failed lookup or a
 * non-economic authority renders no column, so Scan never waits on it.
 */
export default function useScanEconomicThemes(rows, enabled) {
  const isMobile = useIsMobileShell();
  // Phone cards have no theme cell, so they make no lookup.
  const symbols = useMemo(() => (enabled && !isMobile
    ? [...new Set((rows ?? []).map((row) => row.symbol).filter(Boolean))].sort()
    : []), [rows, enabled, isMobile]);
  const { data, isPlaceholderData } = useQuery({
    queryKey: ['scanEconomicThemes', symbols],
    queryFn: () => getEconomicThemeExposures(symbols),
    enabled: symbols.length > 0,
    staleTime: 60_000,
    retry: false,
    placeholderData: keepPreviousData,
  });
  return useMemo(() => {
    if (!symbols.length || data?.authority_mode !== 'economic') return null;
    return function renderEconomicThemesCell(row) {
      if (isPlaceholderData) return '…';
      return (
        <EconomicThemeChips
          themes={data.exposures_by_symbol[row.symbol] ?? []}
          generationId={data.generation_id}
        />
      );
    };
  }, [data, isPlaceholderData, symbols.length]);
}
