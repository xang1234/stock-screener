import { Button, IconButton, Stack, Tooltip, Typography } from '@mui/material';
import BookmarkIcon from '@mui/icons-material/Bookmark';
import BookmarkBorderIcon from '@mui/icons-material/BookmarkBorder';
import { recordThemeEvent } from '../measurement/themeSession';
import { followKey, followTheme, unfollowTheme, useFollows } from './followStore';

/**
 * Follows a theme in a market on this device. `compact` is the icon used
 * inside clickable catalog rows.
 */
export default function FollowButton({
  themeId,
  name,
  market,
  generationId,
  publishedAt,
  lastSeenThemeId,
  mergedFrom,
  surface,
  compact = false,
}) {
  const { follows, saved } = useFollows();
  const key = followKey(themeId, market || null);
  const following = follows.some((follow) => followKey(follow.themeId, follow.market) === key);
  const toggle = (event) => {
    event.stopPropagation(); // a catalog row opens its theme on click
    if (following) unfollowTheme(key);
    else {
      followTheme({
        themeId, market, name, generationId, publishedAt, lastSeenThemeId, mergedFrom,
      });
    }
    recordThemeEvent('follow_changed', surface, {
      themeId,
      generationId,
      market: market || undefined,
      reason: following ? 'unfollowed' : 'followed',
    });
  };
  const where = market ? ` in ${market}` : '';
  const icon = following ? <BookmarkIcon fontSize="small" /> : <BookmarkBorderIcon fontSize="small" />;

  if (compact) {
    const label = `Follow ${name || 'theme'}${where}`;
    const storageNote = saved ? 'saved on this device' : 'this tab only';
    return (
      <Tooltip title={following ? `Following${where} · ${storageNote}` : label}>
        <IconButton size="small" aria-label={label} aria-pressed={following} onClick={toggle}>
          {icon}
        </IconButton>
      </Tooltip>
    );
  }
  return (
    <Stack direction="row" spacing={1} alignItems="center">
      <Button size="small" variant={following ? 'contained' : 'outlined'} startIcon={icon} onClick={toggle}>
        {`${following ? 'Following' : 'Follow'}${where}`}
      </Button>
      <Typography variant="caption" color="text.secondary">
        {saved ? 'Saved on this device' : 'This tab only · not saved'}
      </Typography>
    </Stack>
  );
}
