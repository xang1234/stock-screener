import { useState } from 'react';
import {
  Box,
  Button,
  Drawer,
  Stack,
  Typography,
} from '@mui/material';
import EconomicTaxonomyReview from '../../../components/Themes/EconomicTaxonomyReview';
import ManageSourcesModal from '../../../components/Themes/ManageSourcesModal';

/** Administration kept off the investor overview: sources and taxonomy review. */
export default function EconomicManageDrawer({
  open,
  onClose,
  generationId,
  review,
  onRefreshReview,
  isRefreshingReview,
}) {
  const [sourcesOpen, setSourcesOpen] = useState(false);
  return (
    <Drawer
      anchor="right"
      open={open}
      onClose={onClose}
      PaperProps={{ sx: { width: { xs: '100%', md: 720 } } }}
    >
      <Box sx={{ p: 2 }} role="region" aria-label="Manage economic themes">
        <Stack direction="row" justifyContent="space-between" alignItems="center" sx={{ mb: 1 }}>
          <Typography variant="h5" component="h2">Manage</Typography>
          <Button onClick={onClose}>Close</Button>
        </Stack>
        <Typography variant="body2" color="text.secondary" sx={{ mb: 2, wordBreak: 'break-all' }}>
          Generation {generationId}
        </Typography>
        <Stack direction={{ xs: 'column', sm: 'row' }} spacing={1} sx={{ mb: 2 }}>
          {/* Ingested sources still feed economic evidence (#471). */}
          <Button variant="outlined" onClick={() => setSourcesOpen(true)}>
            Content sources
          </Button>
          <Button variant="outlined" onClick={onRefreshReview} disabled={isRefreshingReview}>
            Refresh taxonomy review
          </Button>
        </Stack>
        <EconomicTaxonomyReview
          review={review}
          onRefresh={onRefreshReview}
          isRefreshing={isRefreshingReview}
        />
        <ManageSourcesModal open={sourcesOpen} onClose={() => setSourcesOpen(false)} />
      </Box>
    </Drawer>
  );
}
