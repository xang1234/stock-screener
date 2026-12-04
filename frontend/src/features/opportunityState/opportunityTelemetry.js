const LIVE_OPPORTUNITY_SURFACES = new Set(['scan', 'daily', 'watchlist']);

/** Best-effort client telemetry. Never blocks or fails the evidence drawer. */
export const recordOpportunityEvidenceOpen = async (market, surface) => {
  if (!LIVE_OPPORTUNITY_SURFACES.has(surface)) return;

  try {
    // Loaded on use: a static import would put axios in the static site's
    // boot bundle, where no live surface ever posts.
    const { postOpportunityEvidenceOpen } = await import('../../api/telemetry');
    await postOpportunityEvidenceOpen(market, surface);
  } catch {
    // Advisory telemetry must not affect the user workflow.
  }
};
