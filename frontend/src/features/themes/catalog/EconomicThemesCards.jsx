import {
  Card,
  CardActionArea,
  CardContent,
  Chip,
  Grid,
  Stack,
  Typography,
} from '@mui/material';
import { METRICS } from './economicCatalogModel';
import RankingValue from './RankingValue';

const [BROAD, ...CHANNELS] = METRICS;

export default function EconomicThemesCards({ rows, onOpen, selectedId }) {
  return (
    <Grid container spacing={2}>
      {rows.map((row) => (
        <Grid item xs={12} md={6} lg={4} key={row.id}>
          <Card
            variant="outlined"
            sx={{ height: '100%', borderColor: row.id === selectedId ? 'primary.main' : undefined }}
          >
            <CardActionArea
              sx={{
                height: '100%',
                alignItems: 'stretch',
                '&.Mui-focusVisible': { outline: '2px solid', outlineColor: 'primary.main', outlineOffset: -2 },
              }}
              onClick={() => onOpen(row)}
            >
              <CardContent>
                <Stack direction="row" justifyContent="space-between" gap={1}>
                  <Typography variant="h6" component="h2">{row.name ?? 'Unnamed theme'}</Typography>
                  <Chip size="small" variant="outlined" label={row.lifecycle ?? 'Lifecycle unavailable'} />
                </Stack>
                <Typography color="text.secondary" sx={{ my: 1 }}>
                  {row.mechanism ?? 'Mechanism unavailable.'}
                </Typography>
                <Stack direction="row" justifyContent="space-between" alignItems="flex-start" sx={{ mb: 1 }}>
                  <Typography variant="body2">Global Broad Confirmation</Typography>
                  <RankingValue focusable={false} metric={BROAD} ranking={row.rankings[BROAD.key]} />
                </Stack>
                {CHANNELS.map((metric) => (
                  <Stack direction="row" justifyContent="space-between" alignItems="flex-start" gap={1} key={metric.key}>
                    <Typography variant="body2">{metric.label}</Typography>
                    <RankingValue compact focusable={false} metric={metric} ranking={row.rankings[metric.key]} />
                  </Stack>
                ))}
                <Typography variant="body2" color="text.secondary" sx={{ mt: 1 }}>
                  {row.stockLabel} · {row.evidenceLabel} · {row.sourceFamilyLabel}
                </Typography>
              </CardContent>
            </CardActionArea>
          </Card>
        </Grid>
      ))}
    </Grid>
  );
}
