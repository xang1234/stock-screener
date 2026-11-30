// A static file names its factors; the live API fits Ken French's only.
export const factorCopy = (factors) => (factors?.kind === 'local_market'
  ? {
    regressedOn: `the local market, ${factors.benchmark} with dividends`,
    coverage: (data) => `market data through ${data.factors_through}.`,
  }
  : {
    regressedOn: 'Fama-French factors',
    coverage: (data) => `factor data through ${data.factors_through} (Ken French, monthly).`
      + ` ${data.days_after_factors} portfolio days after that are left out.`,
  });
