import { useEffect, useMemo, useState } from 'react';
import { Link as RouterLink } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import {
  Alert, Box, Button, Chip, Drawer, IconButton, Link, Stack, Tab, Tabs, Typography,
} from '@mui/material';
import BookmarksIcon from '@mui/icons-material/Bookmarks';
import CloseIcon from '@mui/icons-material/Close';
import { getEconomicThemeHistory } from '../../../api/economicThemes';
import { formatPublishedAt } from '../catalog/economicCatalogModel';
import { recordThemeEvent } from '../measurement/themeSession';
import { themePath } from '../research/researchModel';
import DailyBriefing from './DailyBriefing';
import { describeChanges, historyDays } from './followChanges';
import {
  coalesceFollows,
  followEntries,
  markFollowsRead,
  unfollowTheme,
  useFollows,
  useReconcileFollows,
} from './followStore';

// Note: one history read per updated follow on the open page; a batch
// history endpoint would replace them when follows grow past a page or two.
const PAGE = 20;
const MAX_HISTORY_PAGES = 10;

const hasGeneration = (data, generationId) => (
  Boolean(data?.generations?.some((row) => row.generation_id === generationId))
);

const hasComparableHistory = (data, baselineGenerationId, currentGenerationId) => (
  hasGeneration(data, currentGenerationId)
  && (!baselineGenerationId || hasGeneration(data, baselineGenerationId))
);

async function fetchHistoryThroughGeneration(themeId, days, currentGenerationId) {
  let cursor;
  let asOf;
  let pageDays = days;
  let merged = null;
  for (let page = 0; page < MAX_HISTORY_PAGES; page += 1) {
    const params = cursor ? { days: pageDays, asOf, cursor } : { days };
    const response = await getEconomicThemeHistory(themeId, params);
    const generations = response?.generations ?? [];
    const gaps = response?.gaps ?? [];
    merged = merged
      ? {
        ...response,
        generations: [...merged.generations, ...generations],
        gaps: [...merged.gaps, ...gaps],
      }
      : { ...response, generations, gaps };
    if (
      generations.some((row) => row.generation_id === currentGenerationId)
      || !response?.next_cursor
      || response.next_cursor === cursor
    ) {
      return merged;
    }
    cursor = response.next_cursor;
    asOf = asOf ?? response.as_of;
    pageDays = pageDays ?? response.days;
  }
  return merged;
}

function FollowChanges({ follow, catalog, open }) {
  const days = historyDays(follow.lastSeenPublishedAt);
  const history = useQuery({
    queryKey: ['economicThemeFollowHistory', follow.themeId, catalog.generation_id, days ?? null],
    queryFn: () => fetchHistoryThroughGeneration(follow.themeId, days, catalog.generation_id),
    enabled: open,
    staleTime: (query) => (
      hasComparableHistory(query.state.data, follow.lastSeenGenerationId, catalog.generation_id)
        ? Infinity
        : 0
    ),
    retry: false,
  });
  const canonical = history.data?.canonical_economic_theme_id;
  useEffect(() => {
    if (canonical && canonical !== follow.themeId) {
      coalesceFollows(new Map([[follow.themeId, { themeId: canonical, name: null }]]));
    }
  }, [canonical, follow.themeId]);

  const quiet = (text) => <Typography variant="body2" color="text.secondary">{text}</Typography>;
  if (history.isPending) return <Typography variant="body2" color="text.secondary" role="status">Loading changes…</Typography>;
  if (history.isError) {
    if (history.error?.response?.status === 404) return quiet('No history recorded for this theme yet.');
    return (
      <Alert
        severity="error"
        sx={{ mt: 1 }}
        action={<Button color="inherit" size="small" onClick={() => history.refetch()}>Retry</Button>}
      >
        Could not load changes.
      </Alert>
    );
  }
  const result = describeChanges(history.data, follow, catalog.generation_id);
  if (result.status === 'unavailable') return quiet(result.reason);
  return (
    <>
      {result.changes.length > 0 ? (
        <Box component="ul" sx={{ my: 0.5, pl: 2.5 }}>
          {result.changes.map((text) => <Typography component="li" variant="body2" key={text}>{text}</Typography>)}
        </Box>
      ) : quiet('No tracked changes since you last looked.')}
      {result.notes.map((note) => (
        <Typography key={note} variant="caption" color="text.secondary" display="block">{note}</Typography>
      ))}
    </>
  );
}

function FollowItem({ entry, catalog, open }) {
  const { follow, name, retired, unread } = entry;
  let status = unread ? 'Updated' : 'Up to date';
  if (retired) status = 'Retired';
  const unfollow = () => {
    unfollowTheme(entry.key);
    recordThemeEvent('follow_changed', 'overview', {
      themeId: follow.themeId,
      generationId: catalog.generation_id,
      market: follow.market ?? undefined,
      reason: 'unfollowed',
    });
  };
  return (
    <Box component="li" sx={{ py: 1.5, borderBottom: 1, borderColor: 'divider' }}>
      <Stack direction="row" spacing={1} alignItems="center" flexWrap="wrap" useFlexGap>
        <Link
          component={RouterLink}
          // A retired theme opens the publication it was last seen in.
          to={retired
            ? themePath(follow.lastSeenThemeId ?? follow.themeId, follow.lastSeenGenerationId)
            : themePath(follow.themeId)}
          fontWeight={700}
        >
          {name}
        </Link>
        {follow.market && <Chip size="small" variant="outlined" label={follow.market} />}
        <Chip size="small" label={status} color={unread ? 'primary' : 'default'} variant={unread ? 'filled' : 'outlined'} />
      </Stack>
      {follow.mergedFrom.length > 0 && (
        <Typography variant="body2">
          {`Merged from ${follow.mergedFrom.map((row) => row.name || 'an earlier theme').join(', ')}`}
        </Typography>
      )}
      <Typography variant="caption" color="text.secondary" display="block">
        {`${retired ? 'No longer in the current publication. ' : ''}Last seen ${
          formatPublishedAt(follow.lastSeenPublishedAt) ?? 'never'}`}
      </Typography>
      {unread && <FollowChanges follow={follow} catalog={catalog} open={open} />}
      <Stack direction="row" spacing={1} sx={{ mt: 0.5 }}>
        {unread && (
          <Button size="small" aria-label={`Mark read, ${name}`} onClick={() => markFollowsRead([entry], catalog)}>
            Mark read
          </Button>
        )}
        <Button size="small" color="inherit" aria-label={`Unfollow, ${name}`} onClick={unfollow}>Unfollow</Button>
      </Stack>
    </Box>
  );
}

/** The followed themes and what changed in each since last seen, against `catalog`. */
export default function FollowingInbox({ catalog }) {
  const { follows, saved } = useFollows();
  useReconcileFollows(catalog);
  const [open, setOpen] = useState(false);
  const [shown, setShown] = useState(PAGE);
  const [view, setView] = useState('updates');
  const entries = useMemo(
    // Stable sort: updated first, otherwise in the order followed.
    () => followEntries(follows, catalog).sort((a, b) => Number(b.unread) - Number(a.unread)),
    [catalog, follows],
  );
  const unread = entries.filter((entry) => entry.unread);
  const briefingOpened = () => recordThemeEvent('briefing_open', 'overview', {
    generationId: catalog.generation_id, eligibleCount: follows.length,
  });
  const showView = (_, next) => {
    setView(next);
    if (next === 'briefing') briefingOpened();
  };
  const openDrawer = () => {
    setOpen(true);
    if (view === 'briefing') briefingOpened();
  };

  return (
    <>
      <Button variant="outlined" startIcon={<BookmarksIcon />} onClick={openDrawer}>
        {`Following${unread.length ? ` · ${unread.length} updated` : ''}`}
      </Button>
      <Drawer
        anchor="right"
        open={open}
        onClose={() => setOpen(false)}
        PaperProps={{ sx: { width: { xs: '100%', sm: 440 }, p: 2 }, role: 'dialog', 'aria-labelledby': 'following-title' }}
      >
        <Stack direction="row" justifyContent="space-between" alignItems="center">
          <Typography variant="h6" component="h2" id="following-title">Following</Typography>
          <IconButton aria-label="Close" onClick={() => setOpen(false)}><CloseIcon /></IconButton>
        </Stack>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 1 }}>
          Saved on this device. Not synced to your account or watchlists.
        </Typography>
        {!saved && (
          <Alert severity="warning" sx={{ mb: 1 }}>
            This browser is not saving follows. They last until this tab closes.
          </Alert>
        )}
        <Tabs value={view} onChange={showView} variant="fullWidth" aria-label="Following views" sx={{ mb: 1 }}>
          <Tab label="Updates" value="updates" id="following-tab-updates" aria-controls="following-panel" />
          <Tab label="Daily briefing" value="briefing" id="following-tab-briefing" aria-controls="following-panel" />
        </Tabs>
        <Box role="tabpanel" id="following-panel" aria-labelledby={`following-tab-${view}`}>
          {view === 'briefing' && <DailyBriefing catalog={catalog} follows={follows} />}
          {view === 'updates' && (entries.length === 0 ? (
            <Typography>Follow a theme to see what changes in each new publication.</Typography>
          ) : (
            <>
              <Stack direction="row" justifyContent="space-between" alignItems="center">
                <Typography variant="body2" fontWeight={700}>
                  {unread.length ? `${unread.length} updated since you last looked` : 'All caught up'}
                </Typography>
                <Button size="small" disabled={!unread.length} onClick={() => markFollowsRead(unread, catalog)}>
                  Mark all read
                </Button>
              </Stack>
              <Box component="ul" aria-label="Followed themes" sx={{ listStyle: 'none', m: 0, p: 0 }}>
                {entries.slice(0, shown).map((entry) => (
                  <FollowItem key={entry.key} entry={entry} catalog={catalog} open={open} />
                ))}
              </Box>
              {entries.length > shown && (
                <Button onClick={() => setShown(shown + PAGE)}>
                  {`Show ${Math.min(PAGE, entries.length - shown)} more`}
                </Button>
              )}
            </>
          ))}
        </Box>
      </Drawer>
    </>
  );
}
