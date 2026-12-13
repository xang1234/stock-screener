import {
  Alert,
  Box,
  Button,
  Chip,
  CircularProgress,
  Dialog,
  DialogActions,
  DialogContent,
  DialogTitle,
  Divider,
  Grid,
  Paper,
  Stack,
  Typography,
} from '@mui/material';
import { METRICS, presentRanking } from '../catalog/economicCatalogModel';

function Section({ title, children }) {
  return (
    <Box component="section" sx={{ mt: 2 }}>
      <Typography variant="subtitle1" fontWeight={700}>{title}</Typography>
      <Box sx={{ mt: 0.75 }}>{children}</Box>
    </Box>
  );
}

function EmptyAwareList({ rows, renderRow }) {
  if (!rows?.length) {
    return <Typography color="text.secondary">No published records.</Typography>;
  }
  return <Stack spacing={0.5}>{rows.map(renderRow)}</Stack>;
}

const countOf = (value) => value ?? 'unavailable';

function ThemeResearch({ detail }) {
  const { theme } = detail;
  const evidence = theme.evidence ?? {};
  return (
    <>
      <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ mb: 2 }}>
        <Chip label={theme.lifecycle || 'lifecycle unavailable'} />
        <Chip label={`Identity ${theme.economic_theme_id}`} variant="outlined" />
        <Chip label={`Generation ${detail.generation_id}`} variant="outlined" />
      </Stack>

      <Typography>{theme.definition || 'Definition unavailable.'}</Typography>
      <Typography color="text.secondary" sx={{ mt: 1 }}>
        {theme.mechanism || 'Economic mechanism unavailable.'}
      </Typography>

      <Grid container spacing={1.5} sx={{ mt: 1 }}>
        {METRICS.map((metric) => {
          const shown = presentRanking(theme.rankings?.[metric.key], detail.ranking_cohorts?.[metric.key]);
          return (
            <Grid item xs={12} sm={6} md={4} key={metric.key}>
              <Paper variant="outlined" sx={{ p: 1.5 }} data-testid={`metric-${metric.key}`}>
                <Typography variant="caption" color="text.secondary">{metric.label}</Typography>
                <Typography fontWeight={700}>{shown.label}</Typography>
                <Typography variant="body2" color="text.secondary">
                  {[shown.percentile, shown.cohort].filter(Boolean).join(' · ') || shown.detail}
                </Typography>
              </Paper>
            </Grid>
          );
        })}
      </Grid>

      <Section title="Evidence provenance">
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={2}>
          <Typography>Direct evidence: {countOf(evidence.direct_observation_count)}</Typography>
          <Typography>Derived evidence: {countOf(evidence.derived_observation_count)}</Typography>
          <Typography>Independent source families: {countOf(evidence.source_family_count)}</Typography>
        </Stack>
      </Section>

      <Divider sx={{ my: 2 }} />
      <Section title="Facets">
        <Stack direction="row" spacing={1} useFlexGap flexWrap="wrap">
          {(theme.facets || []).map((facet) => (
            <Chip
              key={`${facet.dimension}:${facet.value || facet.display_value}`}
              label={`${facet.dimension}: ${facet.display_value || facet.value}`}
              size="small"
            />
          ))}
          {!theme.facets?.length && <Typography color="text.secondary">No facets.</Typography>}
        </Stack>
      </Section>

      <Section title="Relationships">
        <EmptyAwareList
          rows={theme.relationships}
          renderRow={(row, index) => (
            <Typography key={row.relationship_id || index}>
              {row.kind} · {row.related_display_name || 'theme unavailable'}
            </Typography>
          )}
        />
      </Section>

      <Section title="Structured signals">
        <EmptyAwareList
          rows={theme.signals}
          renderRow={(row, index) => (
            <Typography key={row.signal_id || index}>
              {row.signal_kind} · {row.canonical_symbol || 'theme-wide'}
            </Typography>
          )}
        />
      </Section>

      <Section title="Developments">
        <EmptyAwareList
          rows={theme.developments}
          renderRow={(row, index) => (
            <Typography key={row.observation_id || index}>
              {row.classification || 'unclassified'} · {row.analysis_channel || 'channel unavailable'}
            </Typography>
          )}
        />
      </Section>

      <Section title="Constituents">
        <EmptyAwareList
          rows={theme.exposures}
          renderRow={(row, index) => (
            <Typography key={row.security_id ?? index}>
              {row.canonical_symbol || `Security ${row.security_id}`} · {row.market || 'market unavailable'} · {
                [...new Set(row.exposures.map((exposure) => exposure.exposure_kind))].join(', ')
              }
            </Typography>
          )}
        />
      </Section>
    </>
  );
}

/** One theme's research detail; `title` names it while the detail loads. */
export default function EconomicThemeDetailModal({
  open,
  title,
  detail,
  error,
  onRetry,
  onClose,
}) {
  let content = <CircularProgress aria-label="Loading theme" />;
  if (detail) {
    content = <ThemeResearch detail={detail} />;
  } else if (error) {
    content = (
      <Alert severity="error" action={<Button color="inherit" onClick={onRetry}>Retry</Button>}>
        Could not load this theme&apos;s research.
      </Alert>
    );
  }
  return (
    <Dialog open={open} onClose={onClose} maxWidth="lg" fullWidth>
      <DialogTitle>{detail?.theme.display_name ?? title}</DialogTitle>
      <DialogContent dividers>{content}</DialogContent>
      <DialogActions>
        <Button onClick={onClose}>Close</Button>
      </DialogActions>
    </Dialog>
  );
}
