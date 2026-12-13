import {
  Box,
  Link,
  List,
  ListItem,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { humanize, safeHttpUrl } from './researchModel';

const CHANNELS = ['technical', 'fundamental', 'narrative'];

function Citation({ citation, onOpen }) {
  const url = safeHttpUrl(citation.url);
  return (
    <ListItem disableGutters sx={{ display: 'block' }}>
      {citation.quote && (
        <Typography component="blockquote" sx={{ m: 0, pl: 1.5, borderLeft: 2, borderColor: 'divider' }}>
          {citation.quote}
        </Typography>
      )}
      {url ? (
        <Link href={url} target="_blank" rel="noopener noreferrer" variant="body2" onClick={onOpen}>
          {new URL(url).hostname}
        </Link>
      ) : (
        <Typography variant="body2" color="text.secondary">Source link unavailable</Typography>
      )}
    </ListItem>
  );
}

export default function EvidenceSection({ theme, onOpenEvidence }) {
  const evidence = theme.evidence ?? {};
  const byChannel = evidence.source_family_count_by_channel ?? {};
  const support = evidence.development_support_counts;
  const cited = (theme.developments ?? []).filter((row) => row.citations?.length);
  return (
    <Stack spacing={2}>
      <Box>
        <Typography variant="h6" component="h2">Provenance</Typography>
        <Typography>
          {evidence.direct_observation_count ?? 'Unavailable'} direct
          {' · '}
          {evidence.derived_observation_count ?? 'Unavailable'} derived observations
          {' · '}
          {evidence.source_family_count ?? 'Unavailable'} independent source families
        </Typography>
        {support && Object.keys(support).length > 0 && (
          <Typography variant="body2" color="text.secondary">
            {Object.entries(support).map(([key, count]) => `${humanize(key) ?? 'Unspecified'}: ${count}`).join(' · ')}
          </Typography>
        )}
      </Box>
      <Table size="small" aria-label="Direct source families by channel">
        <TableHead>
          <TableRow>
            <TableCell>Channel</TableCell>
            <TableCell>Direct source families</TableCell>
          </TableRow>
        </TableHead>
        <TableBody>
          {CHANNELS.map((channel) => {
            const row = byChannel[channel] ?? {};
            return (
              <TableRow key={channel}>
                <TableCell>{humanize(channel)}</TableCell>
                <TableCell>
                  {row.count == null
                    ? humanize(row.reason) ?? 'Unavailable'
                    : `${row.count}${row.window_days ? ` in ${row.window_days} days` : ''}`}
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
      <Box>
        <Typography variant="h6" component="h2">Citations</Typography>
        {cited.length === 0 ? (
          <Typography color="text.secondary">No citations published.</Typography>
        ) : cited.map((development, index) => (
          <Box key={development.observation_id ?? index} sx={{ mt: 1 }}>
            <Typography variant="subtitle2" component="h3">
              {development.facts?.summary || humanize(development.classification) || 'Development'}
            </Typography>
            <List dense disablePadding>
              {development.citations.map((citation, citationIndex) => (
                <Citation key={`${citation.source_id}:${citationIndex}`} citation={citation} onOpen={onOpenEvidence} />
              ))}
            </List>
          </Box>
        ))}
      </Box>
    </Stack>
  );
}
