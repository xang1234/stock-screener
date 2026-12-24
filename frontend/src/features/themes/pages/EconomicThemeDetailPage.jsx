import { useEffect, useRef, useState } from 'react';
import {
  Link as RouterLink,
  useLocation,
  useNavigate,
  useParams,
  useSearchParams,
} from 'react-router-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button, Container, Stack, Tab, Tabs } from '@mui/material';
import ArrowBackIcon from '@mui/icons-material/ArrowBack';
import {
  getEconomicThemeResearch,
  getEconomicThemeResearchDetail,
} from '../../../api/economicThemes';
import { PageSkeleton } from '../../../components/common/LoadingSkeletons';
import { useMarket } from '../../../contexts/MarketContext';
import {
  clearThemeSelectionExcept,
  openTheme,
  recordThemeEvent,
  startThemeAction,
  useDocumentVisible,
  useThemeMeasurement,
} from '../measurement/themeSession';
import { useReconcileFollows } from '../following/followStore';
import ThemeMentionCounts from '../components/ThemeMentionCounts';
import CompaniesSection from '../research/CompaniesSection';
import { companyMarkets, defaultMarket } from '../research/companyActionModel';
import DevelopmentsSection from '../research/DevelopmentsSection';
import EvidenceSection from '../research/EvidenceSection';
import MarketConfirmationSection from '../research/MarketConfirmationSection';
import OverviewSection from '../research/OverviewSection';
import RelationshipsSection from '../research/RelationshipsSection';
import ResearchHeader from '../research/ResearchHeader';
import SignalScorecard from '../research/SignalScorecard';
import {
  SECTIONS,
  backTarget,
  parseSection,
  sectionCounts,
  themePath,
} from '../research/researchModel';

const PREVIEW_AUTHORITIES = new Set(['legacy', 'shadow', 'dual']);

const detailQuery = (themeId, generationId) => ({
  queryKey: ['economicThemeResearchDetail', themeId, generationId ?? null],
  queryFn: () => getEconomicThemeResearchDetail(themeId, { generationId }),
  staleTime: generationId ? Infinity : 0,
  refetchOnMount: generationId ? true : 'always',
  retry: false,
});

function loadFailure(error, pinned) {
  const status = error?.response?.status;
  const code = error?.response?.data?.detail?.code;
  if (status === 404 && code?.startsWith('generation_')) {
    return { message: 'The publication this link was pinned to is no longer available.' };
  }
  if (status === 404) {
    return {
      message: pinned
        ? 'This theme is not in the publication this link was pinned to.'
        : 'This theme is not in the current publication.',
    };
  }
  if (status === 422) return { message: 'This theme link is not valid.' };
  return { message: 'Could not load this theme’s research.', retry: true };
}

const savedCompanyChoices = (state, themeId) => (
  state?.companyAction?.themeId === themeId
    ? state.companyAction
    : { themeId, scope: 'all', market: null, selected: [] }
);

export default function EconomicThemeDetailPage() {
  const { themeId } = useParams();
  const [searchParams] = useSearchParams();
  const location = useLocation();
  const navigate = useNavigate();
  const queryClient = useQueryClient();
  const generationId = searchParams.get('generation') || undefined;
  const section = parseSection(searchParams.get('section'));
  const back = backTarget(location.state);

  const detailResult = useQuery(detailQuery(themeId, generationId));
  const detail = detailResult.data;
  const current = useQuery({
    queryKey: ['economicThemeResearch', 'current'],
    queryFn: () => getEconomicThemeResearch(),
    retry: false,
    refetchInterval: 60_000,
    staleTime: 60_000,
  }).data;
  const economicAuthority = current ? current.generation?.authority_mode === 'economic' : undefined;
  useReconcileFollows(economicAuthority ? current : null);
  useThemeMeasurement(economicAuthority);
  const pageVisible = useDocumentVisible();
  const { selectableMarkets, selectedMarket } = useMarket();
  const [companyChoices, setCompanyChoices] = useState(null);

  const go = (path) => navigate(path, { replace: true, state: location.state });

  useEffect(() => { window.scrollTo(0, 0); }, [themeId]);

  const awaitingCurrent = !generationId && detailResult.isFetching;
  useEffect(() => {
    if (
      !detail
      || awaitingCurrent
      || detailResult.isError
      || (generationId && detail.economic_theme_id === themeId)
    ) return;
    queryClient.setQueryData(detailQuery(detail.economic_theme_id, detail.generation_id).queryKey, detail);
    navigate(themePath(detail.economic_theme_id, detail.generation_id, section), {
      replace: true,
      state: detail.economic_theme_id === themeId
        ? location.state
        : { ...location.state, mergedFrom: themeId, mergedTo: detail.economic_theme_id },
    });
  }, [
    awaitingCurrent,
    detail,
    detailResult.isError,
    generationId,
    location.state,
    navigate,
    queryClient,
    section,
    themeId,
  ]);

  const enteredRef = useRef(null);
  const loaded = Boolean(detail?.theme) && !detailResult.isError && !awaitingCurrent;
  useEffect(() => {
    if (loaded) return;
    enteredRef.current = null;
    clearThemeSelectionExcept(themeId, generationId);
  }, [generationId, loaded, themeId]);

  useEffect(() => {
    if (!pageVisible || !loaded) return;
    const key = `${detail.economic_theme_id}@${detail.generation_id}`;
    if (enteredRef.current === key) return;
    const theme = { economic_theme_id: detail.economic_theme_id, constituents: detail.theme.exposures ?? [] };
    if (openTheme(theme, detail.generation_id)) enteredRef.current = key;
  }, [detail, economicAuthority, loaded, pageVisible]);

  const currentTime = Date.parse(current?.published_at ?? '');
  const detailTime = Date.parse(detail?.published_at ?? '');
  const currentIsOlder = !Number.isNaN(currentTime) && !Number.isNaN(detailTime) && currentTime < detailTime;
  useEffect(() => {
    if (currentIsOlder) queryClient.invalidateQueries({ queryKey: ['economicThemeResearch', 'current'] });
  }, [currentIsOlder, detail?.generation_id, queryClient]);

  const backLink = (
    <Button component={RouterLink} to={back.to} state={back.state} startIcon={<ArrowBackIcon />} sx={{ mb: 1 }}>
      Back to {back.label}
    </Button>
  );

  if (detailResult.isError) {
    const failure = loadFailure(detailResult.error, Boolean(generationId));
    return (
      <Container maxWidth="xl" sx={{ mt: 2, mb: 4 }}>
        {backLink}
        <Alert
          severity={failure.retry ? 'error' : 'warning'}
          action={(
            <>
              {failure.retry && <Button color="inherit" onClick={() => detailResult.refetch()}>Retry</Button>}
              {generationId && (
                <Button color="inherit" onClick={() => go(themePath(themeId, null, section))}>
                  Open current publication
                </Button>
              )}
            </>
          )}
        >
          {failure.message}
        </Alert>
      </Container>
    );
  }
  if (!detail || awaitingCurrent) {
    return (
      <Container maxWidth="xl" sx={{ mt: 2, mb: 4 }}>
        {backLink}
        <PageSkeleton label="Loading theme research" />
      </Container>
    );
  }

  const { theme } = detail;
  const fields = { themeId: detail.economic_theme_id, generationId: detail.generation_id };
  const { mergedFrom, mergedTo } = location.state ?? {};
  const linkState = { ...(location.state ?? {}) };
  delete linkState.mergedFrom;
  delete linkState.mergedTo;
  delete linkState.companyAction;
  const authority = current?.generation?.authority_mode ?? detail.generation?.authority_mode;
  const newerGeneration = current?.generation?.authority_mode === 'economic'
    && current.generation_id !== detail.generation_id
    && !currentIsOlder
    ? current.generation_id
    : null;
  const openCompany = (symbol) => {
    const attribute = startThemeAction();
    if (attribute) recordThemeEvent('company_open', 'detail', attribute([symbol]));
  };
  const choices = companyChoices?.themeId === detail.economic_theme_id
    ? companyChoices
    : savedCompanyChoices(location.state, detail.economic_theme_id);
  const markets = companyMarkets(theme.exposures ?? [], selectableMarkets);
  const market = defaultMarket(markets, choices.market, selectedMarket);
  const changeChoices = (change) => {
    const next = { ...choices, ...change };
    setCompanyChoices(next);
    navigate(`${location.pathname}${location.search}`, {
      replace: true,
      state: { ...location.state, companyAction: next },
    });
  };
  const companies = {
    theme,
    ...fields,
    markets,
    market,
    choices,
    onChoicesChange: changeChoices,
    onOpenCompany: openCompany,
  };
  const counts = sectionCounts(theme);
  const sections = {
    overview: (
      <Stack spacing={2}>
        <Box sx={{ display: 'grid', gridTemplateColumns: { xs: '1fr', md: 'minmax(0, 3fr) minmax(0, 2fr)' }, gap: 2 }}>
          <OverviewSection theme={theme} />
          <SignalScorecard detail={detail} />
        </Box>
        <MarketConfirmationSection
          {...fields}
          markets={markets}
          market={market}
          symbols={(theme.exposures ?? [])
            .filter((group) => group.market === market)
            .map((group) => group.canonical_symbol)
            .filter(Boolean)}
          onMarketChange={(next) => changeChoices({ market: next })}
        />
        {market === 'US' && (
          <ThemeMentionCounts
            symbols={(theme.exposures ?? [])
              .filter((group) => group.market === 'US')
              .map((group) => group.canonical_symbol)}
          />
        )}
        <CompaniesSection
          {...companies}
          preview
          onViewAll={() => go(themePath(detail.economic_theme_id, detail.generation_id, 'companies'))}
        />
      </Stack>
    ),
    companies: <CompaniesSection {...companies} />,
    developments: <DevelopmentsSection theme={theme} />,
    evidence: (
      <EvidenceSection theme={theme} onOpenEvidence={() => recordThemeEvent('evidence_open', 'detail', fields)} />
    ),
    relationships: (
      <RelationshipsSection
        theme={theme}
        generationId={detail.generation_id}
        linkState={linkState}
        onOpenRelationship={(target) => recordThemeEvent(
          'relationship_open', 'detail', { themeId: target, generationId: detail.generation_id },
        )}
      />
    ),
  };

  const redirect = current?.generation?.authority_mode === 'economic'
    ? (current.redirects ?? []).find((row) => row.source_theme_id === detail.economic_theme_id)
    : null;
  const canonicalThemeId = redirect?.canonical_theme_id ?? redirect?.target_theme_id ?? detail.economic_theme_id;
  const canonicalName = current?.generation?.authority_mode === 'economic'
    ? (current.themes ?? []).find((row) => row.economic_theme_id === canonicalThemeId)?.display_name
    : null;
  const followControl = authority === 'economic'
    ? {
      market: selectedMarket,
      themeId: canonicalThemeId,
      name: canonicalName ?? theme.display_name,
      lastSeenThemeId: detail.economic_theme_id,
      mergedFrom: canonicalThemeId !== detail.economic_theme_id
        ? [{ themeId: detail.economic_theme_id, name: theme.display_name }]
        : [],
    }
    : null;

  return (
    <Container maxWidth="xl" sx={{ mt: 2, mb: 4 }}>
      {backLink}
      {newerGeneration && (
        <Alert
          severity="info"
          sx={{ mb: 2 }}
          action={(
            <Button
              color="inherit"
              onClick={() => go(themePath(detail.economic_theme_id, newerGeneration, section))}
            >
              Refresh
            </Button>
          )}
        >
          Newer publication available. This page stays on the publication it opened with.
        </Alert>
      )}
      {mergedFrom && mergedTo === detail.economic_theme_id && (
        <Alert severity="info" sx={{ mb: 2 }}>
          The theme in your link was merged into this one.
        </Alert>
      )}
      {PREVIEW_AUTHORITIES.has(authority) && (
        <Alert severity="info" sx={{ mb: 2 }}>
          Economic Taxonomy preview: production themes still use the legacy view.
        </Alert>
      )}
      <ResearchHeader detail={detail} follow={followControl} />
      <Tabs
        value={section}
        onChange={(_, next) => go(themePath(detail.economic_theme_id, detail.generation_id, next))}
        variant="scrollable"
        allowScrollButtonsMobile
        aria-label="Theme research sections"
        sx={{ borderBottom: 1, borderColor: 'divider', mb: 2 }}
      >
        {SECTIONS.map(({ key, label }) => (
          <Tab
            key={key}
            value={key}
            label={counts[key] == null ? label : `${label} ${counts[key]}`}
            id={`theme-tab-${key}`}
            aria-controls="theme-tabpanel"
          />
        ))}
      </Tabs>
      <Box role="tabpanel" id="theme-tabpanel" aria-labelledby={`theme-tab-${section}`}>
        {sections[section]}
      </Box>
    </Container>
  );
}
