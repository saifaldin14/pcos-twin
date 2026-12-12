import Plotly from 'plotly.js-dist-min'
import createPlotlyComponent from 'react-plotly.js/factory'
import type { Data, Layout } from 'plotly.js'

const PlotlyComponent = createPlotlyComponent(Plotly)

export const palette = {
  ink: '#2b2f3f', ink3: '#7a7d8c', rule: '#ddd5c7', paper: '#f7f3ec',
  ovul: '#3f8a6f', anov: '#8e3b2e', gold: '#c39a3c', blue: '#3e5f8a', plum: '#6d4c7d',
}

export function Plot({ data, layout, height = 320 }: { data: Data[]; layout?: Partial<Layout>; height?: number }) {
  const base: Partial<Layout> = {
    height,
    margin: { l: 56, r: 16, t: 12, b: 40 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'Instrument Sans Variable, sans-serif', size: 12, color: palette.ink },
    xaxis: { gridcolor: palette.rule, zeroline: false, linecolor: palette.ink3 },
    yaxis: { gridcolor: palette.rule, zeroline: false, linecolor: palette.ink3 },
    legend: { orientation: 'h', y: 1.12, x: 0, font: { size: 11 } },
    hovermode: 'x unified',
  }
  return (
    <PlotlyComponent
      data={data}
      layout={{ ...base, ...layout }}
      config={{ displaylogo: false, responsive: true, modeBarButtonsToRemove: ['lasso2d', 'select2d'] }}
      style={{ width: '100%' }}
      useResizeHandler
    />
  )
}
