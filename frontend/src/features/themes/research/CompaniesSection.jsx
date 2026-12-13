import { Link as RouterLink } from 'react-router-dom';
import {
  Chip,
  Link,
  Stack,
  Table,
  TableBody,
  TableCell,
  TableContainer,
  TableHead,
  TableRow,
  Typography,
} from '@mui/material';
import { formatStrength, humanize } from './researchModel';

function ExposureChip({ exposure }) {
  const strength = formatStrength(exposure.exposure_strength);
  const parts = [
    humanize(exposure.exposure_kind) ?? 'Unclassified',
    // Never rated is not the same as weak: a rated 0.00 shows its number.
    strength === null ? 'strength not rated' : `strength ${strength}`,
    humanize(exposure.directness),
  ];
  return <Chip size="small" variant="outlined" label={parts.filter(Boolean).join(' · ')} />;
}

export default function CompaniesSection({ theme, onOpenCompany }) {
  const groups = theme.exposures;
  if (!Array.isArray(groups)) {
    return <Typography color="text.secondary">Companies were not published for this theme.</Typography>;
  }
  if (groups.length === 0) {
    return <Typography color="text.secondary">No companies are linked to this theme.</Typography>;
  }
  const exposure = theme.exposure ?? {};
  const unresolved = exposure.unresolved_exposure_count;
  return (
    <Stack spacing={1.5}>
      <Typography color="text.secondary">
        {exposure.security_count ?? 'Unknown number of'} stocks
        {exposure.markets?.length ? ` in ${exposure.markets.join(', ')}` : ''}.
        {unresolved > 0 && ` ${unresolved} ${unresolved === 1 ? 'exposure' : 'exposures'} could not be matched to a listed security.`}
      </Typography>
      <TableContainer>
        <Table size="small" aria-label="Companies exposed to this theme">
          <TableHead>
            <TableRow>
              <TableCell>Stock</TableCell>
              <TableCell>Market</TableCell>
              <TableCell>Exposure</TableCell>
            </TableRow>
          </TableHead>
          <TableBody>
            {groups.map((group) => (
              <TableRow key={group.security_id ?? `exposure:${group.exposures[0]?.exposure_id}`}>
                <TableCell>
                  {group.canonical_symbol ? (
                    <Link
                      component={RouterLink}
                      to={`/stocks/${encodeURIComponent(group.canonical_symbol)}`}
                      onClick={() => onOpenCompany(group.canonical_symbol)}
                      fontWeight={600}
                    >
                      {group.canonical_symbol}
                    </Link>
                  ) : (
                    <Typography variant="body2" color="text.secondary">Symbol unavailable</Typography>
                  )}
                </TableCell>
                <TableCell>{group.market ?? 'Unavailable'}</TableCell>
                <TableCell>
                  <Stack direction="row" spacing={0.5} useFlexGap flexWrap="wrap">
                    {group.exposures.map((row) => (
                      <ExposureChip key={row.exposure_id} exposure={row} />
                    ))}
                  </Stack>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </TableContainer>
    </Stack>
  );
}
