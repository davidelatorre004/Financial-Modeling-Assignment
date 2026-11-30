"""
charts_interactive.py - interactive (Altair) versions of the app's charts.

Used when the "Interactive" chart style is selected at the top of the page; the "Notebook" style
keeps the original matplotlib charts. Same data, same colours, same meaning: these charts only
add interaction:
    - hover: a vertical rule with the values of every series on that day (tooltip)
    - zoom/pan: mouse wheel and drag on the time axis (double-click to reset)
    - legend: click a series in the legend to highlight it (shift-click for several)

Pure functions (no Streamlit code): each one takes data and returns an Altair chart.
Altair ships with Streamlit, so it adds no dependency.
"""

import altair as alt
import numpy as np
import pandas as pd

# Same colours as the matplotlib charts (net strategy = coral, everything else = shades of blue)
C_STRAT = 'coral'
C_BLUE_DARK = 'steelblue'
C_BLUE_MID = 'cornflowerblue'
C_BLUE_LIGHT = 'lightsteelblue'
C_BAND = '#DCE8F5'               # risk parity periods (a touch stronger than aliceblue, visible on white)
C_RULE = '#94A3B8'               # hover rule
HEIGHT = 380                     # chart height in pixels


def _hover_layers(wide, fields, titles, fmt):
    """Vertical rule that follows the mouse, with a tooltip listing every series on that date.

    wide: DataFrame with a 'Date' column and one column per series (safe field names in `fields`).
    """
    hover = alt.selection_point(fields=['Date'], nearest=True, on='pointerover',
                                clear='pointerout', empty=False)
    rule = alt.Chart(wide).mark_rule(color=C_RULE, strokeWidth=1).encode(
        x='Date:T',
        opacity=alt.condition(hover, alt.value(0.9), alt.value(0)),
        tooltip=[alt.Tooltip('Date:T', format='%d %b %Y')]
                + [alt.Tooltip(f'{f}:Q', title=t, format=fmt) for f, t in zip(fields, titles)],
    ).add_params(hover)
    return rule, hover


def _time_lines(wide, fields, titles, colors, dashes, y_title, y_fmt, tooltip_fmt, legend_orient='top'):
    """Multi-series time chart with hover tooltip, x-zoom and clickable legend."""
    long = wide.melt(id_vars='Date', value_vars=fields, var_name='key', value_name='Value')
    long['Series'] = long['key'].map(dict(zip(fields, titles)))
    legend_sel = alt.selection_point(fields=['Series'], bind='legend')
    zoom = alt.selection_interval(encodings=['x'], bind='scales')
    lines = alt.Chart(long).mark_line(strokeWidth=1.6).encode(
        x=alt.X('Date:T', title=None),
        y=alt.Y('Value:Q', title=y_title, scale=alt.Scale(zero=False), axis=alt.Axis(format=y_fmt)),
        color=alt.Color('Series:N', scale=alt.Scale(domain=titles, range=colors),
                        legend=alt.Legend(orient=legend_orient, title=None, labelLimit=0)),
        strokeDash=alt.StrokeDash('Series:N', scale=alt.Scale(domain=titles, range=dashes), legend=None),
        opacity=alt.condition(legend_sel, alt.value(1), alt.value(0.15)),
    ).add_params(legend_sel, zoom)
    rule, hover = _hover_layers(wide, fields, titles, tooltip_fmt)
    points = alt.Chart(long).mark_circle(size=45).encode(
        x='Date:T', y='Value:Q',
        color=alt.Color('Series:N', scale=alt.Scale(domain=titles, range=colors), legend=None),
    ).transform_filter(hover)
    return alt.layer(lines, rule, points).properties(height=HEIGHT)


def cumulative_chart(df, bench):
    """Value of $1: strategy net (coral), strategy gross (dashed steelblue), static benchmark."""
    wide = pd.DataFrame({'Date': df.index, 'net': df['cum_net'].to_numpy(),
                         'gross': df['cum_gross'].to_numpy(), 'bench': df['cum_6040'].to_numpy()})
    return _time_lines(wide, ['net', 'gross', 'bench'],
                       ['Strategy (net)', 'Strategy (gross)', f'Static {bench}'],   # gross = before transaction costs
                       [C_STRAT, C_BLUE_DARK, C_BLUE_MID], [[1, 0], [5, 3], [1, 0]],
                       'Value of $1 invested', '.2f', '$.2f')


def drawdown_chart(df, bench):
    """Drawdown from the previous peak (in %) of the static benchmark and of the strategy (net)."""
    wide = pd.DataFrame({'Date': df.index, 'bench': 100 * df['drawdown_6040'].to_numpy(),
                         'net': 100 * df['drawdown_net'].to_numpy()})
    return _time_lines(wide, ['bench', 'net'], [f'Static {bench}', 'Strategy (net)'],
                       [C_BLUE_MID, C_STRAT], [[1, 0], [1, 0]], 'Drawdown (%)', '.1f', '.2f')


def _rp_rects(periods, df):
    """Rectangles for the risk parity periods (extended to the next day so 1-day periods show)."""
    rows = []
    for first, last in periods:
        i_last = df.index.get_loc(last)
        rows.append({'start': first, 'end': df.index[min(i_last + 1, len(df) - 1)]})
    return alt.Chart(pd.DataFrame(rows, columns=['start', 'end'])).mark_rect(
        color=C_BAND, opacity=0.9).encode(x='start:T', x2='end:T')


def correlation_chart(df, threshold, corr_window, periods):
    """Rolling correlation, dashed switch threshold, risk parity periods shaded."""
    wide = pd.DataFrame({'Date': df.index, 'corr': df['corr'].to_numpy(),
                         'regime': np.where(df['rp_on'].to_numpy() == 1, 'Risk parity', 'Static')})
    zoom = alt.selection_interval(encodings=['x'], bind='scales')
    line = alt.Chart(wide).mark_line(color=C_BLUE_DARK, strokeWidth=1.6).encode(
        x=alt.X('Date:T', title=None), y=alt.Y('corr:Q', title='Correlation')).add_params(zoom)
    thr = alt.Chart(pd.DataFrame({'y': [threshold]})).mark_rule(
        color=C_BLUE_MID, strokeDash=[6, 4], strokeWidth=1.6).encode(y='y:Q')
    zero = alt.Chart(pd.DataFrame({'y': [0]})).mark_rule(color=C_BLUE_LIGHT, strokeWidth=0.8).encode(y='y:Q')
    hover = alt.selection_point(fields=['Date'], nearest=True, on='pointerover', clear='pointerout', empty=False)
    rule = alt.Chart(wide).mark_rule(color=C_RULE).encode(
        x='Date:T', opacity=alt.condition(hover, alt.value(0.9), alt.value(0)),
        tooltip=[alt.Tooltip('Date:T', format='%d %b %Y'),
                 alt.Tooltip('corr:Q', title=f'Correlation ({corr_window} days)', format='.3f'),
                 alt.Tooltip('regime:N', title='Regime')],
    ).add_params(hover)
    point = line.mark_circle(size=45, color=C_BLUE_DARK).encode(
        x='Date:T', y='corr:Q').transform_filter(hover)
    return alt.layer(_rp_rects(periods, df), zero, thr, line, rule, point).properties(
        height=HEIGHT, title=alt.TitleParams(
            f'Dashed line: switch threshold ({threshold:.2f}) · shaded: in risk parity',
            fontSize=12, fontWeight='normal', color='#64748B', anchor='start'))


def weights_chart(df, periods):
    """Stacked areas: SPY weight at the bottom, IEI on top (top edge = gross exposure)."""
    wide = pd.DataFrame({'Date': df.index, 'spy': df['w_spy'].to_numpy(), 'iei': df['w_iei'].to_numpy()})
    wide['gross'] = wide['spy'] + wide['iei']
    names = ['SPY weight (equity)', 'IEI weight (bonds)']
    long = wide.melt(id_vars='Date', value_vars=['spy', 'iei'], var_name='key', value_name='Value')
    long['Series'] = long['key'].map({'spy': names[0], 'iei': names[1]})
    long['order'] = long['key'].map({'spy': 0, 'iei': 1})   # SPY at the bottom of the stack
    zoom = alt.selection_interval(encodings=['x'], bind='scales')
    areas = alt.Chart(long).mark_area().encode(
        x=alt.X('Date:T', title=None),
        y=alt.Y('Value:Q', stack='zero', title='Weight (× capital)'),
        color=alt.Color('Series:N', scale=alt.Scale(domain=names, range=[C_BLUE_DARK, C_BLUE_LIGHT]),
                        legend=alt.Legend(orient='top', title=None, labelLimit=0)),
        order=alt.Order('order:Q'),
    ).add_params(zoom)
    capital = alt.Chart(pd.DataFrame({'y': [1]})).mark_rule(
        color='midnightblue', strokeDash=[6, 4], strokeWidth=1.2).encode(y='y:Q')
    rule, _ = _hover_layers(wide, ['spy', 'iei', 'gross'],
                            ['SPY weight', 'IEI weight', 'Gross exposure'], '.2f')
    return alt.layer(_rp_rects(periods, df), areas, capital, rule).properties(
        height=HEIGHT, title=alt.TitleParams(
            'Dashed line: capital (1×) – above it is leverage · shaded: in risk parity',
            fontSize=12, fontWeight='normal', color='#64748B', anchor='start'))


def monte_carlo_chart(bands, sample_paths, n_sim, n_months):
    """Fan chart: 50 paths, 5-95 and 25-75 percentile bands, median, initial capital."""
    months = np.arange(n_months + 1)
    p5, p25, p50, p75, p95 = bands
    pct = pd.DataFrame({'Month': months, 'p5': p5, 'p25': p25, 'p50': p50, 'p75': p75, 'p95': p95})
    paths = pd.DataFrame(sample_paths.T, columns=[f'path {i}' for i in range(len(sample_paths))])
    paths['Month'] = months
    paths = paths.melt(id_vars='Month', var_name='path', value_name='Value')

    # One shared colour scale, so all the elements appear in a single legend
    kinds = ['Simulated paths (50 shown)', '5th–95th percentile', '25th–75th percentile', 'Median',
             'Initial capital']
    scale = alt.Scale(domain=kinds, range=[C_BLUE_LIGHT, '#FFD9CC', '#FFB59C', C_STRAT, 'black'])
    color = lambda k: alt.Color('kind:N', scale=scale, legend=alt.Legend(orient='top', title=None, labelLimit=0))

    x = alt.X('Month:Q', title='Month', scale=alt.Scale(domain=[0, n_months], nice=False))
    lines = alt.Chart(paths).transform_calculate(kind=f'"{kinds[0]}"').mark_line(
        strokeWidth=0.7, opacity=0.8).encode(x=x, y=alt.Y('Value:Q', title='Value of $1 invested'),
                                             detail='path:N', color=color(0))
    outer = alt.Chart(pct).transform_calculate(kind=f'"{kinds[1]}"').mark_area(opacity=0.55).encode(
        x=x, y='p5:Q', y2='p95:Q', color=color(1))
    inner = alt.Chart(pct).transform_calculate(kind=f'"{kinds[2]}"').mark_area(opacity=0.7).encode(
        x=x, y='p25:Q', y2='p75:Q', color=color(2))
    median = alt.Chart(pct).transform_calculate(kind=f'"{kinds[3]}"').mark_line(strokeWidth=2.5).encode(
        x=x, y='p50:Q', color=color(3))
    capital = alt.Chart(pd.DataFrame({'y': [1], 'kind': [kinds[4]]})).mark_rule(
        strokeDash=[2, 3], strokeWidth=1.2).encode(y='y:Q', color=color(4))
    hover = alt.selection_point(fields=['Month'], nearest=True, on='pointerover', clear='pointerout',
                                empty=False)
    rule = alt.Chart(pct).mark_rule(color=C_RULE).encode(
        x='Month:Q', opacity=alt.condition(hover, alt.value(0.9), alt.value(0)),
        tooltip=[alt.Tooltip('Month:Q'), alt.Tooltip('p95:Q', title='95th percentile', format='$.2f'),
                 alt.Tooltip('p75:Q', title='75th percentile', format='$.2f'),
                 alt.Tooltip('p50:Q', title='Median', format='$.2f'),
                 alt.Tooltip('p25:Q', title='25th percentile', format='$.2f'),
                 alt.Tooltip('p5:Q', title='5th percentile', format='$.2f')],
    ).add_params(hover)
    return alt.layer(lines, outer, inner, median, capital, rule).properties(
        height=HEIGHT + 40, title=alt.TitleParams(
            f'Monte Carlo simulation of the strategy: {n_sim:,} scenarios over {n_months} months (50 shown)',
            fontSize=14, anchor='start'))
