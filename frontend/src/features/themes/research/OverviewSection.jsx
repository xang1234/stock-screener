import { useId } from 'react';
import { Chip, Paper, Stack, Typography } from '@mui/material';
import { plural } from '../catalog/economicCatalogModel';
import { evidenceSentence, isBoilerplateDefinition } from './researchModel';

function Stocks({ theme }) {
  const count = theme.exposure?.security_count;
  const exposuresPublished = Array.isArray(theme.exposures);
  const symbols = [...new Set((theme.exposures ?? []).map((group) => group.canonical_symbol).filter(Boolean))];
  if (!exposuresPublished && count == null) {
    return <Typography variant="body2" color="text.secondary">Companies were not published for this theme.</Typography>;
  }
  if (count === 0 || (count == null && symbols.length === 0)) {
    return <Typography variant="body2" color="text.secondary">No listed stocks linked yet.</Typography>;
  }
  return (
    <Stack direction="row" spacing={0.75} alignItems="center" useFlexGap flexWrap="wrap">
      <Typography variant="body2" fontWeight={600}>
        {count == null ? 'Listed stocks' : plural(count, 'listed stock')}
        {symbols.length > 0 && ':'}
      </Typography>
      {symbols.slice(0, 6).map((symbol) => (
        <Chip key={symbol} size="small" variant="outlined" label={symbol} sx={{ fontFamily: 'monospace' }} />
      ))}
      {symbols.length > 6 && <Typography variant="body2" color="text.secondary">+{symbols.length - 6}</Typography>}
    </Stack>
  );
}

export default function OverviewSection({ theme }) {
  const headingId = useId();
  return (
    <Paper variant="outlined" component="section" aria-labelledby={headingId} sx={{ p: 2, height: '100%' }}>
      <Stack spacing={1.5}>
        <Typography id={headingId} variant="overline" component="h2" color="text.secondary" lineHeight={1.5}>
          Why it’s on the radar
        </Typography>
        <Typography
          component="blockquote"
          variant="h6"
          fontWeight={500}
          sx={{ m: 0, pl: 1.5, borderLeft: 3, borderColor: 'primary.main' }}
        >
          {theme.mechanism || 'No mechanism published for this theme.'}
        </Typography>
        {!isBoilerplateDefinition(theme.definition) && <Typography>{theme.definition}</Typography>}
        <Typography variant="body2">{evidenceSentence(theme.evidence)}</Typography>
        <Stocks theme={theme} />
      </Stack>
    </Paper>
  );
}
