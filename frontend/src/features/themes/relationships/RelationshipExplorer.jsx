import { useId, useState } from 'react';
import { Link as RouterLink } from 'react-router-dom';
import { useQuery } from '@tanstack/react-query';
import { Alert, Box, Button, Chip, IconButton, Link, Typography } from '@mui/material';
import ChevronRightIcon from '@mui/icons-material/ChevronRight';
import ExpandMoreIcon from '@mui/icons-material/ExpandMore';
import { getEconomicThemeResearchDetail } from '../../../api/economicThemes';
import { humanize, themePath } from '../research/researchModel';

// Mirrors EconomicThemeDetailPage's detailQuery so a hop and the page it
// links to share one cached read; the page should import this once it can change.
const detailQuery = (themeId, generationId) => ({
  queryKey: ['economicThemeResearchDetail', themeId, generationId ?? null],
  queryFn: () => getEconomicThemeResearchDetail(themeId, { generationId }),
  staleTime: generationId ? Infinity : 0,
  retry: false,
});

// The related theme's place, read from the published direction and the viewed end's role.
const DIRECTIONS = {
  narrower_to_broader: { source: 'Broader theme', target: 'Narrower theme' },
  symmetric: { source: 'Two-way', target: 'Two-way' },
};
const FLOWS = { source: 'outgoing', target: 'incoming' };
const SHARED_SHOWN = 10;
const TOGGLE_WIDTH = 30;

function directionLabel({ direction, role }) {
  if (!direction) return null;
  const known = DIRECTIONS[direction]?.[role];
  if (known) return known;
  return FLOWS[role] ? `${humanize(direction)}, ${FLOWS[role]}` : humanize(direction);
}

/** One published edge seen from its parent; `path` holds only this branch's ancestors. */
function edgeOf(row, path) {
  const targetId = row.related_canonical_theme_id ?? null;
  const cycle = targetId !== null && path.has(targetId);
  return {
    targetId,
    name: row.related_display_name || 'Unnamed theme',
    merged: row.related_status === 'merged',
    cycle,
    expandable: targetId !== null && !cycle,
    kind: humanize(row.kind) ?? 'Related',
    direction: directionLabel(row),
  };
}

/** Companies both themes publish an exposure to, matched by resolved security. */
function sharedText(parent, child) {
  if (!Array.isArray(parent) || !Array.isArray(child)) return null;
  const ids = new Set(parent.map((group) => group.security_id).filter((id) => id != null));
  const symbols = child
    .filter((group) => group.security_id != null && ids.has(group.security_id))
    .map((group) => group.canonical_symbol || 'symbol unavailable');
  if (symbols.length === 0) return 'No shared companies in published exposures.';
  const more = symbols.length - SHARED_SHOWN;
  return `Shared companies (exposure overlap, not a stated link): ${symbols.slice(0, SHARED_SHOWN).join(', ')}${
    more > 0 ? `, and ${more} more` : ''}`;
}

export default function RelationshipExplorer({ theme, generationId, linkState, onOpenRelationship }) {
  return (
    <RelationshipList
      theme={theme}
      path={new Set([theme.economic_theme_id])}
      label="Related themes"
      links={{ generationId, linkState, onOpenRelationship }}
    />
  );
}

function RelationshipList({ theme, path, label, links }) {
  const rows = theme.relationships;
  if (!Array.isArray(rows)) {
    return <Typography color="text.secondary">Relationships were not published for this theme.</Typography>;
  }
  if (rows.length === 0) {
    return <Typography color="text.secondary">No related themes published.</Typography>;
  }
  return (
    <Box component="ul" aria-label={label} sx={{ listStyle: 'none', m: 0, p: 0 }}>
      {rows.map((row, index) => (
        <RelationshipNode
          key={row.relationship_id ?? index}
          row={row}
          parent={theme}
          path={path}
          links={links}
        />
      ))}
    </Box>
  );
}

function RelationshipNode({ row, parent, path, links }) {
  const edge = edgeOf(row, path);
  const [open, setOpen] = useState(false);
  const regionId = useId();
  const child = useQuery({ ...detailQuery(edge.targetId, links.generationId), enabled: open && edge.expandable });
  const childTheme = child.data?.theme;
  const shared = childTheme && sharedText(parent.exposures, childTheme.exposures);

  return (
    <Box component="li" sx={{ py: 0.25 }}>
      <Box sx={{ display: 'flex', flexWrap: 'wrap', alignItems: 'center', columnGap: 0.75, rowGap: 0.5 }}>
        {edge.expandable ? (
          <IconButton
            size="small"
            aria-label={`Related themes of ${edge.name}`}
            aria-expanded={open}
            aria-controls={open ? regionId : undefined}
            onClick={() => setOpen(!open)}
            sx={{ '&.Mui-focusVisible': { outline: 2, outlineColor: 'primary.main' } }}
          >
            {open ? <ExpandMoreIcon fontSize="small" /> : <ChevronRightIcon fontSize="small" />}
          </IconButton>
        ) : (
          <Box aria-hidden sx={{ width: TOGGLE_WIDTH, flexShrink: 0 }} />
        )}
        {edge.targetId ? (
          <Link
            component={RouterLink}
            to={themePath(edge.targetId, links.generationId)}
            state={links.linkState}
            onClick={() => links.onOpenRelationship(edge.targetId)}
            variant="body2"
            sx={{ overflowWrap: 'anywhere' }}
          >
            {edge.name}
          </Link>
        ) : (
          <Typography component="span" variant="body2" color="text.secondary">
            Retired or unavailable theme
          </Typography>
        )}
        {edge.merged && <Typography component="span" variant="body2" color="text.secondary">(merged)</Typography>}
        <Chip size="small" label={edge.kind} />
        {edge.direction && <Chip size="small" variant="outlined" label={edge.direction} />}
        {edge.cycle && <Chip size="small" variant="outlined" label="Cycle (already in path)" />}
      </Box>
      {open && (
        <Box
          id={regionId}
          sx={{ ml: `${TOGGLE_WIDTH / 2}px`, pl: { xs: 1, sm: 2 }, py: 0.5, borderLeft: 1, borderColor: 'divider' }}
        >
          {childTheme ? (
            <>
              {shared && <Typography variant="body2" color="text.secondary" sx={{ mb: 0.5 }}>{shared}</Typography>}
              <RelationshipList
                theme={childTheme}
                path={new Set([...path, edge.targetId, childTheme.economic_theme_id].filter(Boolean))}
                label={`Themes related to ${edge.name}`}
                links={links}
              />
            </>
          ) : child.isFetching || child.isPending ? (
            <Typography role="status" variant="body2" color="text.secondary">Loading related themes…</Typography>
          ) : (
            <Alert
              severity="error"
              action={<Button color="inherit" size="small" onClick={() => child.refetch()}>Retry</Button>}
            >
              Could not load related themes.
            </Alert>
          )}
        </Box>
      )}
    </Box>
  );
}
