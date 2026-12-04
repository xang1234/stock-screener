import { render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import StaticChartViewerModalLazy from './StaticChartViewerModalLazy';

const modalSpy = vi.fn();
vi.mock('./StaticChartViewerModal', () => ({
  default: (props) => {
    modalSpy(props);
    return <div data-testid="static-chart-modal">{props.initialSymbol}</div>;
  },
}));

describe('StaticChartViewerModalLazy', () => {
  it('mounts the chart modal only once it opens', async () => {
    const { container, rerender } = render(
      <StaticChartViewerModalLazy open={false} initialSymbol="NVDA" />,
    );
    expect(container).toBeEmptyDOMElement();
    expect(modalSpy).not.toHaveBeenCalled();

    rerender(<StaticChartViewerModalLazy open initialSymbol="NVDA" />);

    expect(await screen.findByTestId('static-chart-modal')).toHaveTextContent('NVDA');
    expect(modalSpy).toHaveBeenCalledWith(expect.objectContaining({ open: true, initialSymbol: 'NVDA' }));
  });
});
