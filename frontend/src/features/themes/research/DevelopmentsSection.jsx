import { Box, Chip, List, ListItem, Stack, Typography } from '@mui/material';
import { formatPublishedAt } from '../catalog/economicCatalogModel';
import { humanize, splitByDate } from './researchModel';

// The published support value, worded; no direction is inferred from it.
const SUPPORT_LABELS = {
  present: 'Concrete development reported',
  absent: 'No concrete development',
  unresolved: 'Development unresolved',
};

function DatedGroups({ rows, field, title, emptyText, renderRow }) {
  if (!Array.isArray(rows)) {
    return <Typography color="text.secondary">{title} were not published for this theme.</Typography>;
  }
  if (rows.length === 0) return <Typography color="text.secondary">{emptyText}</Typography>;
  const { dated, undated } = splitByDate(rows, field);
  return (
    <>
      {dated.length > 0 && <List dense disablePadding>{dated.map(renderRow)}</List>}
      {undated.length > 0 && (
        <Box sx={{ mt: 1 }}>
          <Typography variant="subtitle2" component="h3">Undated {title.toLowerCase()}</Typography>
          <List dense disablePadding>{undated.map(renderRow)}</List>
        </Box>
      )}
    </>
  );
}

function Signal({ signal }) {
  const at = formatPublishedAt(signal.available_at);
  return (
    <ListItem disableGutters>
      <Typography variant="body2">
        {[at, humanize(signal.signal_kind) ?? 'Signal', signal.canonical_symbol ?? 'theme-wide']
          .filter(Boolean)
          .join(' · ')}
      </Typography>
    </ListItem>
  );
}

function Development({ development }) {
  const facts = development.facts ?? {};
  const at = formatPublishedAt(development.published_at);
  const event = [facts.actor, facts.action, facts.object].filter(Boolean).join(' · ');
  const chips = [
    SUPPORT_LABELS[development.development_support] ?? humanize(development.development_support),
    facts.status && `Status: ${facts.status}`,
    humanize(development.analysis_channel),
    humanize(development.classification),
  ].filter(Boolean);
  return (
    <ListItem disableGutters sx={{ display: 'block' }}>
      {at && <Typography variant="caption" color="text.secondary">{at}</Typography>}
      <Typography>{facts.summary || event || 'Summary unavailable.'}</Typography>
      {facts.summary && event && (
        <Typography variant="body2" color="text.secondary">{event}</Typography>
      )}
      <Stack direction="row" spacing={0.5} useFlexGap flexWrap="wrap" sx={{ mt: 0.5 }}>
        {chips.map((label) => <Chip key={label} size="small" variant="outlined" label={label} />)}
      </Stack>
      {facts.quantities?.length > 0 && (
        <Typography variant="body2" sx={{ mt: 0.5 }}>{facts.quantities.join(' · ')}</Typography>
      )}
    </ListItem>
  );
}

export default function DevelopmentsSection({ theme }) {
  return (
    <Stack spacing={2}>
      <Box>
        <Typography variant="h6" component="h2">Developments</Typography>
        <DatedGroups
          rows={theme.developments}
          field="published_at"
          title="Developments"
          emptyText="No developments published."
          renderRow={(row, index) => <Development key={row.observation_id ?? index} development={row} />}
        />
      </Box>
      <Box>
        <Typography variant="h6" component="h2">Structured signals</Typography>
        <DatedGroups
          rows={theme.signals}
          field="available_at"
          title="Signals"
          emptyText="No signals published."
          renderRow={(row, index) => <Signal key={row.signal_id ?? index} signal={row} />}
        />
      </Box>
    </Stack>
  );
}
