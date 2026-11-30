// The 95% two-sided cutoff, for alpha and every exposure alike.
export const SIGNIFICANT_T = 1.96;
// A true minus sign, and no sign on a value that rounds to zero.
export const signed = (value, digits, plus = '') => {
  const text = Math.abs(value).toFixed(digits);
  if (Number(text) === 0) return text;
  return `${value < 0 ? '−' : plus}${text}`;
};
export const formatPct = (value) => `${signed(value, 1, '+')}%`;

// A static file names its factors; the live API fits Ken French's only.
const leftOut = ({ days_after_factors: days }) => {
  if (days === 1) return ' 1 portfolio day after that is left out.';
  return days > 0 ? ` ${days} portfolio days after that are left out.` : '';
};

export const factorCopy = (factors) => (factors?.kind === 'local_market'
  ? {
    regressedOn: `the local market, ${factors.benchmark} with dividends`,
    // The local fit takes the risk-free rate as 0.
    excess: '',
    data: `${factors.benchmark} data`,
    refresh: '',
    coverage: (data) => `market data through ${data.factors_through}.${leftOut(data)}`,
  }
  : {
    regressedOn: 'Fama-French factors',
    excess: ' above the risk-free rate',
    data: 'Ken French data',
    refresh: ' Ken French posts new data about once a month.',
    coverage: (data) => `factor data through ${data.factors_through} (Ken French, monthly).${leftOut(data)}`,
  });
