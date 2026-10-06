"""Rearrangeable staging view. Analysis and portable records live elsewhere."""
import base64
import json

from dash import Input, Output, State, callback_context, dcc, html, no_update
import plotly.graph_objects as go

from . import comparison_service as service
from .comparison_records import MAX_BYTES, csv_export, encode, reopen


def control(label, component):
    return html.Div([html.Label(label), component], className='bc-control', role='group',
                    **{'aria-label': label})


def build_view():
    from .retrieval import _archs4_annotations, cached_query_vector
    samples = service.catalog()
    options = [{'label': f'{r.study_id} · {r.sample_name} · {r.tissue} · {r.condition}', 'value': r.sample_id}
               for r in samples.itertuples() if cached_query_vector(r.sample_id) is not None]
    annotations = _archs4_annotations()
    tissues = sorted(annotations.tissue.dropna().unique()) if annotations is not None else []
    return html.Main(className='bc-root', children=[
        html.Div([html.H2('Compare samples'), html.P('Staging preview. Individual sample comparisons are available. Rich metadata, group eligibility and pathway methods are still under validation.')], className='bc-intro'),
        html.Div(className='bc-grid', children=[
            html.Aside(className='bc-controls', children=[
                control('OSDR samples (up to 8)', dcc.Dropdown(id='bc-queries', options=options,
                    value=[options[0]['value']] if options else [], multi=True)),
                html.P('The first sample retrieves Earth matches. Each selected sample is then scored against your selected matches; no samples are pooled.', className='bc-hint'),
                html.P(f'{len(options):,} samples with cached embeddings; {len(samples)-len(options):,} catalog samples excluded from this view because they lack cached embeddings.', className='bc-hint'),
                control('Reference species', dcc.Dropdown(id='bc-species', options=[{'label':'All species','value':'all'},
                    {'label':'Human','value':'human'},{'label':'Mouse','value':'mouse'}], value='all', clearable=False)),
                control('Derived tissue category', dcc.Dropdown(id='bc-tissue', options=tissues, value=None, placeholder='All tissue categories')),
                html.P('Existing derived tissue labels. Canonical organ, disease, treatment and study-context filters await the verified metadata database.', className='bc-hint'),
                control('Number of matches', dcc.Dropdown(id='bc-topk', options=[5,10,30], value=5, clearable=False)),
                html.Button('Search within subset', id='bc-search', className='bc-primary'),
                html.P('Find the best matches across the eligible reference corpus. All species and no tissue constraint searches the full corpus.', className='bc-hint'),
                html.Button('Filter current results', id='bc-filter'),
                html.P('Narrow the last search using these species and tissue controls. Keeps original scores and ranks; does not search for replacement matches.', className='bc-hint'),
                html.H3('Saved comparisons'),
                dcc.Upload(id='bc-upload', children=html.Button('Reopen comparison JSON'), accept='.json', multiple=False),
                html.Button('Save comparison JSON', id='bc-save'),
                html.Button('Export selected samples CSV', id='bc-csv'),
            ]),
            html.Div(className='bc-work', children=[
                html.P('Choose samples and run a search.', id='bc-status', role='status'),
                html.Div(id='bc-results'),
                control('Earth matches to compare', dcc.Dropdown(id='bc-selected', options=[], multi=True, value=[])),
                html.Button('Compare selected samples', id='bc-compare'),
                html.Div(id='bc-comparison'),
                html.Details([html.Summary('Pathway analyses and group eligibility'),
                    html.P('Unavailable: the supplied pathway table contains study–tissue flight/ground contrasts, not individual scores. The original scorer, head weights, encoder hash, gene-set release and resampling settings are not yet validated.'),
                    html.P('Earth-sample pathway scores and validated gene contributions have not been located. Cancer comparisons also require matched pathway methods, case/sample mapping and within-study contrast definitions.'),
                    html.P('No group summaries are computed here. Biological replicates, treatment, species, tissue and flight/ground eligibility must be validated before aggregation. Missing annotations remain missing.')]),
                html.Details([html.Summary('Analysis record'),html.Pre(id='bc-provenance')]),
            ]),
        ]),
        dcc.Store(id='bc-record'), dcc.Store(id='bc-origin'), dcc.Download(id='bc-download'),
    ])


def result_table(rows):
    if not rows:
        return html.P('No matches satisfy these constraints. Missing annotations are not treated as negative findings.')
    columns = [('retrieval_rank','Rank'),('gsm','Sample'),('score','Cosine'),('species','Species'),
               ('tissue','Derived tissue'),('gse','Recorded GEO series')]
    table = html.Div(html.Table([html.Thead(html.Tr([html.Th(title) for _,title in columns])),
        html.Tbody([html.Tr([html.Td(f'{r[key]:.6f}' if key=='score' else str(r.get(key,'')))
                            for key,_ in columns]) for r in rows])]), className='bc-table-wrap')
    return html.Div([table,html.Details([html.Summary('Source metadata for retrieved samples'),
        html.P('GEO annotations from the existing ARCHS4 metadata cache. Derived tissue categories remain separate from source text. Blank source fields mean unavailable.'),
        *[html.Div([html.H4(html.A(r['gsm'],href='https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc='+r['gsm'],target='_blank',rel='noopener noreferrer')),
                    html.P(r.get('title') or 'Title unavailable'),
                    html.Dl([html.Dt('Source name'),html.Dd(r.get('source_name') or 'Unavailable'),
                             html.Dt('Source characteristics'),html.Dd(r.get('characteristics') or 'Unavailable')])]) for r in rows]])])


def comparison_view(record):
    rows = record['comparisons']
    if not rows:
        return html.P('Select Earth matches to compare their scores across the selected OSDR samples.')
    fig = go.Figure()
    for sid in record['query_ids']:
        subset = [r for r in rows if r['sample_id']==sid]
        fig.add_trace(go.Scatter(x=[r['gsm'] for r in subset], y=[r['score'] for r in subset],
                                name=sid, mode='markers', marker={'size':10},
                                hovertemplate='%{x}<br>Cosine %{y:.6f}<extra>%{fullData.name}</extra>'))
    fig.update_layout(template='plotly_white', height=430, margin=dict(l=65,r=20,t=25,b=80),
                      yaxis_title='Embedding cosine similarity', xaxis_title='Selected Earth sample',
                      legend={'orientation':'h','y':-0.3}, font={'family':'Inter, sans-serif'})
    query_metadata = {r['sample_id']: r for r in rows}
    annotation_columns = [('sample_id', 'OSDR sample'), ('study_id', 'Study'),
                          ('tissue', 'Tissue'), ('condition', 'Condition'),
                          ('strain', 'Strain'), ('sex', 'Sex'), ('duration', 'Duration')]
    return html.Div([html.H3('Individual sample scores'),
        html.P('Each point is one OSDR sample versus one selected Earth sample. Cosine similarity does not establish biological equivalence. Small float32 differences from scan scores may occur.'),
        dcc.Graph(figure=fig, config={'displaylogo':False,'toImageButtonOptions':{'format':'svg','filename':'bridge-rna-comparison'},
                  'modeBarButtonsToRemove':['select2d','lasso2d']}, responsive=True),
        html.Div(html.Table([html.Thead(html.Tr([html.Th(c) for c in ['OSDR sample','Tissue','Condition','Earth sample','Cosine']])),
            html.Tbody([html.Tr([html.Td(r['sample_id']),html.Td(r['tissue']),html.Td(r['condition']),
                                html.Td(r['gsm']),html.Td(f"{r['score']:.6f}")]) for r in rows])]),className='bc-table-wrap'),
        html.Details([html.Summary('OSDR source metadata'),
            html.P('Source annotations from selected_sample_metadata.tsv. These fields have not been harmonized for group eligibility; unavailable values stay missing. Each query is a separate mouse sample, not a study summary.'),
            html.Div(html.Table([
                html.Thead(html.Tr([html.Th(label) for _, label in annotation_columns])),
                html.Tbody([html.Tr([html.Td(row.get(key) or 'Unavailable') for key, _ in annotation_columns])
                            for row in query_metadata.values()])]), className='bc-table-wrap')]),
        html.P('Use the plot camera control to download a vector SVG. CSV and JSON retain full precision.')])


def register(app):
    @app.callback(Output('bc-record','data'),Output('bc-origin','data'),Output('bc-status','children'),
        Output('bc-selected','options'),Output('bc-selected','value'),Output('bc-queries','value'),
        Input('bc-search','n_clicks'),Input('bc-filter','n_clicks'),Input('bc-compare','n_clicks'),Input('bc-upload','contents'),
        State('bc-queries','value'),State('bc-species','value'),State('bc-tissue','value'),State('bc-topk','value'),
        State('bc-record','data'),State('bc-origin','data'),State('bc-selected','value'),prevent_initial_call=True)
    def update(search_click, filter_click, compare_click, upload, queries, species, tissue, topk, record, origin, selected):
        trigger = callback_context.triggered_id
        try:
            if trigger == 'bc-upload':
                if not upload or len(upload)>MAX_BYTES*1.5:
                    raise ValueError('Comparison file exceeds 2 MB limit')
                payload=base64.b64decode(upload.split(',',1)[1],validate=True).decode('utf-8')
                record, status = reopen(payload, service.versions())
                origin=None
                message=('Exact snapshot restored. No search was run.' if status=='exact' else
                         'Version mismatch: showing the saved snapshot only. No scores were recomputed or substituted. Run a new search to use current data.')
            elif trigger == 'bc-compare':
                if not record or queries != record['query_ids']:
                    raise ValueError('OSDR selection changed. Run Search within subset to apply these samples before comparing.')
                record=service.select_matches(record,selected)
                message=f"Compared {len(record['query_ids'])} included individual OSDR samples with {len(record['selected_ids'])} Earth matches; 0 selected queries excluded. No study-level aggregation."
            elif trigger == 'bc-filter':
                record=service.filter_results(origin,species,tissue or '')
                message=f"Filter current results: {len(record['results'])} of {len(origin['results'])} previously retrieved matches remain. Original query and ranks retained. No replacement matches retrieved."
            else:
                record,count=service.search(queries,species,tissue or '',int(topk))
                origin=record
                message=f"Search within subset: {len(record['results'])} best matches from {count:,} eligible reference samples. Query: {record['query_ids'][0]}."
            options=[{'label':f"{r['gsm']} · {r.get('tissue','')} · {r['score']:.6f}",'value':r['gsm']} for r in record['results']]
            return record,origin,message,options,record['selected_ids'],record['query_ids']
        except (ValueError,KeyError,TypeError,UnicodeError) as exc:
            return no_update,no_update,f'Cannot apply analysis: {exc}',no_update,no_update,no_update

    @app.callback(Output('bc-results','children'),Output('bc-comparison','children'),Output('bc-provenance','children'),Input('bc-record','data'))
    def render(record):
        if not record:
            return [],[],''
        return html.Div([html.P('Active query samples: '+ '; '.join(record['query_ids']),className='bc-identities'),result_table(record['results'])]),comparison_view(record),json.dumps(
            {k:record[k] for k in ['query_ids','mode','filters','versions','eligibility']},indent=2)

    @app.callback(Output('bc-save','disabled'),Output('bc-csv','disabled'),Output('bc-filter','disabled'),
                  Output('bc-compare','disabled'),Input('bc-record','data'),Input('bc-origin','data'),Input('bc-selected','value'))
    def availability(record, origin, selected):
        return not bool(record),not bool(record and record['comparisons']),not bool(origin),not bool(record and selected and record['versions']==service.versions())

    @app.callback(Output('bc-download','data'),Input('bc-save','n_clicks'),Input('bc-csv','n_clicks'),
                  State('bc-record','data'),prevent_initial_call=True)
    def download(save,csv,record):
        if not record:
            return no_update
        if callback_context.triggered_id=='bc-save':
            return dict(content=encode(record),filename='bridge-rna-comparison-v1.json',type='application/json')
        chosen=set(record['selected_ids'])
        metadata={r['gsm']:r for r in record['results'] if r['gsm'] in chosen}
        rows=[{**metadata[r['gsm']],**{f'query_{k}':v for k,v in r.items() if k not in ('gsm','score')},
               'comparison_cosine':r['score'],'data_version':record['versions']['data'],
               'model_version':record['versions']['model']} for r in record['comparisons']]
        return dict(content=csv_export(rows),filename='bridge-rna-selected-comparisons.csv',type='text/csv')
