import { Link as RouterLink } from 'react-router-dom';
import { Link, List, ListItem, Typography } from '@mui/material';
import { humanize, themePath } from './researchModel';

export default function RelationshipsSection({ theme, generationId, linkState, onOpenRelationship }) {
  const rows = theme.relationships;
  if (!Array.isArray(rows)) {
    return <Typography color="text.secondary">Relationships were not published for this theme.</Typography>;
  }
  if (rows.length === 0) {
    return <Typography color="text.secondary">No related themes published.</Typography>;
  }
  return (
    <List dense disablePadding aria-label="Related themes">
      {rows.map((row, index) => {
        const target = row.related_canonical_theme_id;
        return (
          <ListItem key={row.relationship_id ?? index} disableGutters>
            <Typography variant="body2">
              {humanize(row.kind) ?? 'Related'}
              {' · '}
              {target ? (
                <Link
                  component={RouterLink}
                  to={themePath(target, generationId)}
                  state={linkState}
                  onClick={() => onOpenRelationship(target)}
                >
                  {row.related_display_name || 'Unnamed theme'}
                </Link>
              ) : (
                <Typography component="span" variant="body2" color="text.secondary">
                  Retired or unavailable theme
                </Typography>
              )}
              {row.related_status === 'merged' && ' (merged)'}
            </Typography>
          </ListItem>
        );
      })}
    </List>
  );
}
