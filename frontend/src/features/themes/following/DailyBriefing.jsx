import { Link as RouterLink } from 'react-router-dom';
import { useQueries } from '@tanstack/react-query';
import {
  Alert, Box, Button, Chip, Link, Stack, Typography,
} from '@mui/material';
import { getEconomicThemeBriefing } from '../../../api/economicThemes';
import { safeHttpUrl } from '../research/researchModel';
import {
  TYPE_LABELS,
  adverseReason,
  briefingMarkets,
  degradedNotes,
  followedSessions,
  formatSessionDate,
  itemLinkState,
  itemPath,
  itemText,
  staleNote,
} from './briefingModel';

function Citations({ detail }) {
  if (!detail.citations?.length) {
    return <Typography variant="caption" color="text.secondary" display="block">No citation published</Typography>;
  }
  return (
    <Box component="ul" aria-label="Citations" sx={{ my: 0.5, pl: 2.5 }}>
      {detail.citations.map((citation, index) => {
        const url = safeHttpUrl(citation.url);
        return (
          <Typography component="li" variant="caption" key={`${citation.source_id}:${index}`}>
            {citation.quote && `“${citation.quote}” `}
            {url ? (
              <Link href={url} target="_blank" rel="noopener noreferrer">{new URL(url).hostname}</Link>
            ) : (
              <Box component="span" color="text.secondary">Unverified source, no safe link</Box>
            )}
          </Typography>
        );
      })}
    </Box>
  );
}

function BriefingItem({ item }) {
  const evidence = item.item_type === 'material_fact' || item.item_type === 'adverse_evidence';
  const reason = item.item_type === 'adverse_evidence' && item.detail.summary ? adverseReason(item.detail) : null;
  return (
    <Box component="li" data-item={item.item_id} sx={{ py: 1, borderBottom: 1, borderColor: 'divider' }}>
      <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
        <Link component={RouterLink} to={itemPath(item)} state={itemLinkState(item)} fontWeight={700}>
          {item.display_name || 'Unnamed theme'}
        </Link>
        <Chip
          size="small"
          label={TYPE_LABELS[item.item_type] ?? item.item_type}
          color={item.item_type === 'adverse_evidence' ? 'warning' : 'default'}
          variant="outlined"
        />
      </Stack>
      <Typography variant="body2" sx={{ overflowWrap: 'anywhere' }}>{itemText(item)}</Typography>
      {reason && <Typography variant="caption" display="block">{reason}</Typography>}
      {evidence && <Citations detail={item.detail} />}
      {item.scan_id && (
        <Typography variant="caption" color="text.secondary" display="block">
          {`From market scan ${item.scan_id.slice(0, 8)}`}
        </Typography>
      )}
    </Box>
  );
}

/**
 * Cited changes for the followed themes, read in one batch per market and
 * filtered here, so the server never sees the follows. Shown in the app only.
 */
export default function DailyBriefing({ catalog, follows }) {
  const markets = briefingMarkets(follows, catalog?.market);
  const reads = useQueries({
    queries: markets.map((market) => ({
      queryKey: ['economicThemeBriefing', market],
      queryFn: () => getEconomicThemeBriefing({ market }),
      staleTime: 60_000,
      retry: false,
    })),
  });

  if (!follows.length) return <Typography>Follow a theme to see its daily briefing here.</Typography>;
  if (!markets.length) {
    return <Typography>Select a market to load the daily briefing for these follows.</Typography>;
  }
  if (reads.every((read) => read.isPending)) {
    return <Typography variant="body2" color="text.secondary" role="status">Loading briefing…</Typography>;
  }
  const failed = reads
    .map((read, index) => ({ market: markets[index], read }))
    .filter(({ read }) => read.isError);
  const briefings = reads.map((read) => read.data).filter(Boolean);
  if (!briefings.length && failed.length) {
    return (
      <Alert
        severity="error"
        action={<Button color="inherit" size="small" onClick={() => failed.forEach(({ read }) => read.refetch())}>Retry</Button>}
      >
        Could not load the daily briefing.
      </Alert>
    );
  }
  const sessions = followedSessions(briefings, follows, catalog?.market);
  const days = briefings.find(Boolean)?.days;
  const loadedMarkets = briefings.map((row) => row.market).filter(Boolean);
  const hasPending = reads.some((read) => read.isPending);
  return (
    <>
      <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>
        Cited changes per market session. Shown in this app only; nothing is sent to you elsewhere.
      </Typography>
      {hasPending && (
        <Typography variant="caption" color="text.secondary" role="status" display="block" sx={{ mb: 1 }}>
          Loading remaining markets…
        </Typography>
      )}
      {failed.map(({ market, read }) => (
        <Alert
          key={market}
          severity="error"
          sx={{ mb: 1 }}
          action={<Button color="inherit" size="small" onClick={() => read.refetch()}>Retry</Button>}
        >
          {`Could not load the ${market} daily briefing.`}
        </Alert>
      ))}
      {briefings.map(staleNote).filter(Boolean).map((note) => (
        <Alert key={note} severity="warning" sx={{ mb: 1 }}>{note}</Alert>
      ))}
      {[...new Set(briefings.flatMap(degradedNotes))].map((note) => (
        <Alert key={note} severity="warning" sx={{ mb: 1 }}>{note}</Alert>
      ))}
      {sessions.length === 0 && briefings.length > 0 && !hasPending ? (
        <Typography>
          {failed.length
            ? `No changes in ${loadedMarkets.join(', ')}${days ? ` in the last ${days} sessions` : ''}.`
            : `No changes for the themes you follow${days ? ` in the last ${days} sessions` : ''}.`}
        </Typography>
      ) : sessions.map((session) => {
        const heading = `${formatSessionDate(session.sessionDate)} · ${session.market}`;
        const id = `briefing-${session.market}-${session.sessionDate}`;
        return (
          <Box component="section" key={id} aria-labelledby={id} sx={{ mt: 2 }}>
            <Typography variant="subtitle2" component="h3" id={id}>{heading}</Typography>
            {session.notes.map((note) => (
              <Typography key={note} variant="caption" color="text.secondary" display="block">{note}</Typography>
            ))}
            <Box component="ul" sx={{ listStyle: 'none', m: 0, p: 0 }}>
              {session.items.map((item) => <BriefingItem key={item.item_id} item={item} />)}
            </Box>
          </Box>
        );
      })}
    </>
  );
}
