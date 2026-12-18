"""Checks for `massivora webview`: config rebasing, the read-only queries, the
pair analysis behind the views, and the Dash callbacks end to end.

The fixture (`webview_fixture.py`) builds a small project with scores in an msv
shard and in an older-pipeline zarr store, and a config that still names the
machine the project was computed on. The callbacks are driven through Flask's
test client, the same requests the browser sends.
"""
import base64
import json
import os
import shutil
import sqlite3
from contextlib import closing

import numpy as np
import pytest

pytest.importorskip('dash')

from massivora import main as cli
from massivora.db import STATUS
from massivora.analyzer import J_ALPHABET, WebviewAnalyzer, decode_alignment_row, j_block_norm
from massivora.webserver import (HEATMAP_TOP_PAIRS, SEQUENTIAL, PairNotAvailable, ProjectStore,
                                 ProteinIndex, ScoreScale, create_app, load_webview_config)

from webview_fixture import (J_KEPT, LENGTHS, OLD_ROOT, PLANTED, SAVED, SEQUENCES, build_project,
                             j_block)


@pytest.fixture(scope='module')
def project(tmp_path_factory):
    root = tmp_path_factory.mktemp('webview') / 'demo'
    config = build_project(root)
    return str(root), config


@pytest.fixture(scope='module')
def store(project):
    root, config = project
    cfg = load_webview_config(config, system_config=os.path.join(root, 'system.yml'))
    return ProjectStore(cfg)


# -- configuration ---------------------------------------------------------------

def test_config_falls_back_to_the_config_directory(project):
    root, config = project
    cfg = load_webview_config(config, system_config=os.path.join(root, 'system.yml'))
    assert cfg['project']['project_path'] == root
    assert cfg['database']['filename'] == os.path.join(root, 'job_db.sqlite3')
    assert cfg['paths'] == {'monomers': os.path.join(root, 'msa'),
                            'couplings': os.path.join(root, 'ecs')}


def test_workdir_rebases_absolute_paths_under_the_old_root(project, tmp_path):
    root, config = project
    copy = tmp_path / 'copy'
    shutil.copytree(root, copy)
    import yaml
    with open(config) as f:
        cfg = yaml.safe_load(f)
    cfg['database']['filename'] = OLD_ROOT + '/db/job_db.sqlite3'
    cfg['paths']['couplings'] = OLD_ROOT + '/ecs'
    cfg['paths']['monomers'] = '/elsewhere/entirely/msa'
    alt = copy / 'alt.yml'
    alt.write_text(yaml.safe_dump(cfg))
    out = load_webview_config(str(alt), workdir=str(copy), system_config=str(copy / 'system.yml'))
    assert out['project']['project_path'] == str(copy)
    assert out['database']['filename'] == str(copy / 'db' / 'job_db.sqlite3')
    assert out['paths']['couplings'] == str(copy / 'ecs')
    # outside the old root and missing here: found by its base name
    assert out['paths']['monomers'] == str(copy / 'msa')


def test_missing_workdir_or_database_is_an_error(project, tmp_path):
    root, config = project
    system = os.path.join(root, 'system.yml')
    with pytest.raises(FileNotFoundError):
        load_webview_config(config, workdir=str(tmp_path / 'nope'), system_config=system)
    cfg = load_webview_config(config, workdir=str(tmp_path), system_config=system)
    with pytest.raises(FileNotFoundError, match='--workdir'):
        ProjectStore(cfg)


def test_cli_parses_webview():
    args = cli._build_parser().parse_args(
        ['webview', 'p.yml', '--workdir', '/data/p', '--port', '9000'])
    assert (args.command, args.project_config, args.workdir, args.port, args.host) == \
        ('webview', 'p.yml', '/data/p', 9000, '127.0.0.1')


# -- queries -----------------------------------------------------------------------

def test_store_never_writes(store):
    with pytest.raises(sqlite3.OperationalError):
        with store.connect() as conn:
            conn.execute("DELETE FROM couplings")


def test_progress(store):
    p = store.Progress()
    assert p['alignments']['total'] == 4 and p['alignments']['finished'] == 3
    assert p['alignments']['counts'][None] == 1
    c = p['couplings']
    assert (c['total'], c['finished'], c['done'], c['concatenated']) == (6, 4, 3, 3)
    assert p['running'] == [{'stage': 'couplings', 'job_id': 'job7', 'running': 1,
                             'oldest_claim': pytest.approx(p['running'][0]['oldest_claim'])}]


def test_finished_jobs_sort_page_and_filter(store):
    rows, total, page = store.Jobs('couplings')
    assert total == 3 and page == 0
    assert [r['name'] for r in rows] == ['P1-P2', 'P1-P3', 'P2-P3']      # log LR, highest first
    rows, _, _ = store.Jobs('couplings', sort_col='name', sort_dir='desc')
    assert [r['name'] for r in rows] == ['P2-P3', 'P1-P3', 'P1-P2']
    rows, _, _ = store.Jobs('couplings', sort_col='id; DROP TABLE couplings')   # not a column
    assert [r['name'] for r in rows][0] == 'P1-P2'
    assert [r['name'] for r in store.Jobs('couplings', hits_only=True)[0]] == ['P1-P2']
    assert [r['name'] for r in store.Jobs('couplings', min_pcontact=0.5)[0]] == ['P1-P2']
    # Beff/L is 50 / L: 2.500 for P1-P2, 2.273 for P1-P3, 2.778 for P2-P3; P1-P3 is not confident
    assert [r['name'] for r in store.Jobs('couplings', min_neffoverL=2.4)[0]] == ['P1-P2', 'P2-P3']
    assert [r['name'] for r in store.Jobs('couplings', confident_only=True)[0]] == ['P1-P2', 'P2-P3']
    assert [r['name'] for r in store.Jobs('couplings', min_neffoverL=2.6, confident_only=True)[0]] == \
        ['P2-P3']
    rows, total, page = store.Jobs('couplings', page=7, page_size=2)
    assert (total, page, [r['name'] for r in rows]) == (3, 1, ['P2-P3'])
    assert [r['name'] for r in store.Jobs('couplings', status='FAILED')[0]] == ['P1-Q9-2']
    rows, total, _ = store.Jobs('alignments')
    assert [r['pid'] for r in rows] == ['P1', 'P2', 'P3'] and total == 3


def _names(found):
    return sorted(r['name'] for r in found['couplings'])


def _pids(found):
    return sorted(r['pid'] for r in found['alignments'])


@pytest.mark.parametrize('text, couplings, alignments', [
    ('P1', ['P1-P2', 'P1-P3', 'P1-Q9-2'], ['P1']),
    ('P1 P2', ['P1-P2'], ['P1', 'P2']),
    ('P2 P1', ['P1-P2'], ['P1', 'P2']),                 # either order
    ('P2, P1', ['P1-P2'], ['P1', 'P2']),
    ('P1-P2', ['P1-P2'], ['P1', 'P2']),                 # the job name
    ('P2-P1', ['P1-P2'], ['P1', 'P2']),                 # the name reversed
    ('Q9-2-P3', ['P3-Q9-2'], ['P3', 'Q9-2']),           # reversed, hyphenated isoform
    ('Q9-2', ['P1-Q9-2', 'P2-Q9-2', 'P3-Q9-2'], ['Q9-2']),
    ('P1 P2 P3', ['P1-P2', 'P1-P3', 'P2-P3'], ['P1', 'P2', 'P3']),
    ('P1 nothing', [], ['P1']),
    ("x' OR 1=1 --", [], []),
])
def test_search(store, text, couplings, alignments):
    found = store.Search(text)
    assert _names(found) == couplings
    assert _pids(found) == alignments
    assert found['couplings_total'] == len(couplings)
    assert all(m.how is None for m in found['loose'])      # exact, or nothing at all


@pytest.mark.parametrize('text, couplings, alignments, how', [
    ('p2 p1', ['P1-P2'], ['P1', 'P2'], ['case', 'case']),
    ('p2-p1', ['P1-P2'], ['P1', 'P2'], ['case', 'case']),        # a pair name, half by half
    ('q9', ['P1-Q9-2', 'P2-Q9-2', 'P3-Q9-2'], ['Q9-2'], ['prefix']),
    ('p', [], [], [None]),                                         # too short to match loosely
    # 'p' + 'q9': no pair joins the proteins of two different words
    ('P q9', [], ['Q9-2'], [None, 'prefix']),
    ('P1 q9', ['P1-Q9-2'], ['P1', 'Q9-2'], ['prefix']),
])
def test_search_matches_loosely(store, text, couplings, alignments, how):
    found = store.Search(text)
    assert _names(found) == couplings and _pids(found) == alignments
    assert [m.how for m in found['loose']] == how
    assert store.Search('')['tokens'] == []


def test_listing_is_read_again_when_the_database_changes(tmp_path):
    root = tmp_path / 'demo'
    config = build_project(root)
    store = ProjectStore(load_webview_config(config, system_config=str(root / 'system.yml')),
                         listing_max_age=0)
    assert [r['name'] for r in store.Jobs('couplings', sort_col='pid2', sort_dir='desc')[0]] == \
        ['P1-P3', 'P2-P3', 'P1-P2']                        # protein codes sort like the IDs; ties by id
    first = store.Listing('couplings')
    assert store.Listing('couplings') is first             # the database has not changed
    with closing(sqlite3.connect(root / 'job_db.sqlite3')) as conn, conn:
        conn.execute("UPDATE couplings SET status = ? WHERE name = 'P1-P3'", (STATUS['FAILED'],))
    assert store.Jobs('couplings')[1] == 3                 # the old listing, while the new one is read
    store._slots['couplings'].thread.join(10)
    assert store.Listing('couplings') is not first
    assert [r['name'] for r in store.Jobs('couplings')[0]] == ['P1-P2', 'P2-P3']


def test_protein_index_resolves_words_loosely():
    index = ProteinIndex(['SCOA_HELPY', 'SCOB_HELPY', 'O25952_HELPY', 'O25211_HELPY', 'P0A7L0', 'Q9-2'])
    def resolve(word):
        m = index.Resolve(word)
        return m.pids, m.how
    assert resolve('SCOA_HELPY') == (['SCOA_HELPY'], 'exact')
    assert resolve('scoa_helpy') == (['SCOA_HELPY'], 'case')
    assert resolve('ScoA') == (['SCOA_HELPY'], 'entry')
    assert resolve('O25952') == (['O25952_HELPY'], 'entry')
    assert resolve('sco') == (['SCOA_HELPY', 'SCOB_HELPY'], 'prefix')
    assert resolve('O25') == (['O25211_HELPY', 'O25952_HELPY'], 'prefix')
    assert resolve('coa') == (['SCOA_HELPY'], 'contains')
    assert resolve('SCAO') == (['SCOA_HELPY'], 'similar')          # two letters swapped
    assert resolve('P0A7L1') == (['P0A7L0'], 'similar')            # one letter wrong
    assert resolve('zzzz') == ([], None)
    m = index.Resolve('O', limit=1)
    assert m.how is None                                            # one letter: no loose match
    m = index.Resolve('O25', limit=1)
    assert (m.pids, m.total) == (['O25211_HELPY'], 2)


def test_resolve_pair(store):
    assert store.ResolvePair('P2 P1') == ('P1-P2', None)
    assert store.ResolvePair('P1-P3') == ('P1-P3', None)
    name, problem = store.ResolvePair('P1')
    assert name is None and '3 coupling jobs' in problem
    assert store.ResolvePair('nope')[0] is None


# -- pairs ---------------------------------------------------------------------------

def test_load_pair_from_shard(store):
    analyzer = store.LoadPair('P1-P2')
    assert store.LoadPair('P1-P2') is analyzer                  # cached
    assert analyzer.ChainLengths() == (12, 8)
    assert analyzer.N_eff == 50
    block = analyzer.CouplingBlock('inter')
    assert block.shape == (len(SAVED['P1']), len(SAVED['P2']))
    assert list(block.index) == [c + 1 for c in SAVED['P1']]
    assert list(block.columns) == [c + 1 for c in SAVED['P2']]
    top = analyzer.TopPairsTable(3)
    ra, rb, value = PLANTED
    assert (top['res_a'][0], top['res_b'][0]) == (ra, rb)
    assert top['score'][0] == pytest.approx(value, abs=1e-2)
    norm = analyzer.TopPairsTable(3, normalized=True)
    assert (norm['res_a'][0], norm['res_b'][0]) == (ra, rb)     # same ranking, other scale
    assert analyzer.CouplingBlock('full').shape == (20, 20)


def test_load_pair_from_zarr_store(store):
    analyzer = store.LoadPair('P2-P3')
    assert analyzer.ChainLengths() == (LENGTHS['P2'], LENGTHS['P3'])
    assert analyzer.CouplingBlock('inter').shape == (len(SAVED['P2']), len(SAVED['P3']))
    assert store.ScoreSource(store.CouplingRow('P2-P3')) == 'zarr store'
    assert store.ScoreSource(store.CouplingRow('P1-P2')) == 'msv shard 000'


def test_pairs_without_a_score(store):
    with pytest.raises(PairNotAvailable, match='Failed'):
        store.LoadPair('P1-Q9-2')
    with pytest.raises(KeyError):
        store.LoadPair('P9-P8')


def test_query_sequence(store):
    assert store.QuerySequence('P1') == SEQUENCES['P1']
    assert store.QuerySequence('absent') is None
    assert store.QuerySequence(None) is None


# -- analysis ------------------------------------------------------------------------

def test_decode_alignment_row():
    assert decode_alignment_row([0, 1, 20, -20, -1, 21]) == '-AYayX'


def test_residue_numbering(store):
    analyzer = store.LoadPair('P1-P2')
    assert analyzer.GlobalIndex('A', 1) == 0
    assert analyzer.GlobalIndex('b', 1) == 12
    assert analyzer.ChainResidue(13) == ('B', 1)
    assert analyzer.ChainResidue(12) == ('A', 12)
    for chain, residue in (('A', 0), ('A', 13), ('B', 9), ('C', 1)):
        with pytest.raises(ValueError):
            analyzer.GlobalIndex(chain, residue)


def test_pooling_keeps_the_strongest_cell(store):
    analyzer = store.LoadPair('P1-P2')
    block = analyzer.CouplingBlock('full')
    pooled = WebviewAnalyzer.PoolForDisplay(block, max_cells=6)
    assert pooled['factor'] == (4, 4) and pooled['z'].shape == (5, 5)
    ra, rb, value = PLANTED
    gi, gj = ra, LENGTHS['P1'] + rb                     # 1-based labels of the planted cell
    assert np.nanmax(pooled['z']) == pytest.approx(value, abs=1e-2)
    # a click on the bin holding the planted cell resolves to it
    y = pooled['y'][(gi - 1) // 4]
    x = pooled['x'][(gj - 1) // 4]
    r, c, score = WebviewAnalyzer.StrongestCellInBin(block, y, x, pooled['factor'])
    assert (r, c) == (gi, gj) and score == pytest.approx(value, abs=1e-2)
    unpooled = WebviewAnalyzer.PoolForDisplay(block, max_cells=400)
    assert unpooled['factor'] == (1, 1) and unpooled['z'].shape == (20, 20)


def test_kth_strongest_score_counts_each_pair_once(store):
    analyzer = store.LoadPair('P1-P2')
    inter = analyzer.CouplingBlock('inter')
    values = np.sort(inter.to_numpy().ravel())[::-1]
    assert WebviewAnalyzer.KthStrongestScore(inter, 1) == pytest.approx(values[0])
    assert WebviewAnalyzer.KthStrongestScore(inter, 50) == pytest.approx(values[49])
    assert WebviewAnalyzer.KthStrongestScore(inter, inter.size) is None    # no more pairs than k
    full = analyzer.CouplingBlock('full')
    upper = np.sort(full.to_numpy()[np.triu_indices(full.shape[0], 1)])[::-1]
    assert WebviewAnalyzer.KthStrongestScore(full, 50, symmetric=True) == pytest.approx(upper[49])
    holes = inter.copy()
    holes.iloc[0, :] = np.nan
    finite = np.sort(holes.to_numpy()[np.isfinite(holes.to_numpy())])[::-1]
    assert WebviewAnalyzer.KthStrongestScore(holes, 50) == pytest.approx(finite[49])


@pytest.mark.parametrize('top, cut, share', [(0.15, 0.1187, 0.8), (2.37, 0.4, 0.8), (1.0, 0.5, 0.6)])
def test_score_scale_gives_the_top_pairs_their_share(top, cut, share):
    scale = ScoreScale(top, cut, share=share)
    assert scale.Position(0) == 0 and scale.Position(-1) == 0 and scale.Position(top) == pytest.approx(1)
    assert scale.Position(cut) == pytest.approx(1 - share)                 # the bend
    for x in np.linspace(0, 1, 11):
        assert scale.Position(scale.Score(x)) == pytest.approx(x)
    stops = scale.Colorscale()
    positions = [p for p, _ in stops]
    assert positions == sorted(positions) and positions[0] == 0 and positions[-1] == 1
    # every ramp colour sits at the score that maps onto its place on the ramp
    for i, color in enumerate(SEQUENTIAL):
        p = scale.Score(i / (len(SEQUENTIAL) - 1)) / top
        assert [p_ for p_, c in stops if c == color] == [pytest.approx(p)]
    assert [p for p, _ in stops if p == pytest.approx(cut / top)]
    tickvals, ticktext = scale.Ticks()
    assert tickvals[:2] == [0, pytest.approx(1 - share)] and ticktext[:2] == ['0', f"{cut:.3g}"]
    assert tickvals == sorted(tickvals) and tickvals[-1] <= 1 + 1e-9


@pytest.mark.parametrize('cut', [None, 0.0, -0.1, 1.0, 2.0])
def test_score_scale_is_linear_without_a_usable_cut(cut):
    scale = ScoreScale(1.0, cut)
    assert scale.cut is None and scale.Position(0.3) == pytest.approx(0.3)
    assert scale.Colorscale() == [[round(i / 7, 9), c] for i, c in enumerate(SEQUENTIAL)]
    assert scale.Ticks() == ([0, 0.25, 0.5, 0.75, 1.0], ['0', '0.25', '0.50', '0.75', '1.00'])


def test_j_block_norm_leaves_out_the_gap():
    block = np.zeros((21, 21))
    block[0, :] = block[:, 0] = 9.0                   # gap row and column
    block[1, 2], block[3, 4] = 3.0, 4.0
    assert j_block_norm(block) == pytest.approx(5.0)


def test_residue_pair_j(store):
    analyzer = store.LoadPair('P1-P2')
    record = store.JRecord(store.CouplingRow('P1-P2'))
    assert store.JRecord(store.CouplingRow('P1-P2')) is record            # kept open
    ra, rb, _ = PLANTED
    J = analyzer.ResiduePairJ('A', ra, 'B', rb, record)
    assert list(J.index) == list(J_ALPHABET) and list(J.columns) == list(J_ALPHABET)
    i, j = J_KEPT['P1-P2'][0]
    assert np.array_equal(J.to_numpy(), j_block('P1-P2', i, j).astype(float))
    assert np.array_equal(analyzer.ResiduePairJ('B', rb, 'A', ra, record).to_numpy(), J.to_numpy().T)
    # kept as (4, 18): A residue 5 and B residue 7, asked the way round it was given
    assert np.array_equal(analyzer.ResiduePairJ('B', 7, 'A', 5, record).to_numpy(),
                          j_block('P1-P2', 18, 4).astype(float))
    assert analyzer.ResiduePairJ('A', 1, 'B', 1, record).isna().all().all()   # not kept: all NaN
    with pytest.raises(ValueError, match='two different'):
        analyzer.ResiduePairJ('A', 2, 'A', 2, record)
    # P1-P3 keeps every residue pair
    full = store.JRecord(store.CouplingRow('P1-P3'))
    assert full.complete and len(full) == 22 * 21 // 2
    J = store.LoadPair('P1-P3').ResiduePairJ('B', 10, 'A', 1, full)
    assert np.array_equal(J.to_numpy(), j_block('P1-P3', 0, 21).astype(float).T)



# -- the app, end to end ---------------------------------------------------------------

def _dispatch(app, client, name, inputs, state=(), changed=()):
    """POST one callback request as the browser does.

    `name` is the callback's function name; `inputs` and `state` give its
    values in order. Returns the response (component id -> property -> value),
    or None for PreventUpdate.
    """
    key, cb = next((k, v) for k, v in app.callback_map.items()
                   if getattr(v.get('callback'), '__name__', None) == name)
    multi = key.startswith('..')
    parts = key.strip('.').split('...') if multi else [key]
    outs = [{'id': p.rsplit('.', 1)[0], 'property': p.rsplit('.', 1)[1]} for p in parts]

    def spec(items, values):
        return [{'id': item['id'], 'property': item['property'], 'value': value}
                for item, value in zip(items, values)]

    payload = {
        'output': key,
        'outputs': outs if multi else outs[0],
        'inputs': spec(cb['inputs'], inputs),
        'state': spec(cb['state'], state),
        'changedPropIds': list(changed),
    }
    res = client.post('/_dash-update-component', json=payload)
    if res.status_code == 204:
        return None
    assert res.status_code == 200, res.get_data(as_text=True)
    return res.get_json()['response']


def _walk(node):
    """Every component of a rendered tree, its props included."""
    if isinstance(node, list):
        for item in node:
            yield from _walk(item)
    elif isinstance(node, dict) and 'props' in node:
        yield node
        for value in node['props'].values():
            yield from _walk(value)


def _find(tree, id_):
    return next(c for c in _walk(tree) if c['props'].get('id') == id_)


def _hrefs(tree):
    return [c['props']['href'] for c in _walk(tree) if c['props'].get('href')]


def _text(component):
    """All the text of a rendered component tree."""
    if component is None:
        return ''
    if isinstance(component, (str, int, float)):
        return str(component)
    if isinstance(component, list):
        return ' '.join(_text(c) for c in component)
    return _text(component.get('props', {}).get('children'))


@pytest.fixture(scope='module')
def app_client(store):
    app = create_app(store)
    return app, app.server.test_client()


def _route(app, client, path, search='', memory=None):
    """The page the router renders for a URL: (page, last pair or None, title)."""
    res = _dispatch(app, client, 'route', [path, search], [memory])
    return res['page']['children'], res.get('last-pair', {}).get('data'), res['page-title']['data']


def test_every_url_serves_the_app(app_client):
    app, client = app_client
    for path in ('/', '/status', '/jobs/alignments', '/search', '/pair/P1-P2', '/pair/P1-P2/j'):
        assert client.get(path).status_code == 200
    index = client.get('/').get_data(as_text=True)
    assert 'bootstrap' in index and 'fontawesome' in index and index.count('name="viewport"') == 1
    layout = json.dumps(client.get('/_dash-layout').get_json())
    assert 'sidebar-toggle' in layout and 'fa-bars' in layout


def test_router(app_client):
    app, client = app_client
    page, last, title = _route(app, client, '/')
    assert _find(page, 'status-body') and last is None and title.startswith('Status ·')
    assert 'Page not found' in _text(_route(app, client, '/nowhere')[0])
    assert 'Page not found' in _text(_route(app, client, '/pair/P1-P2/k')[0])
    page, last, _ = _route(app, client, '/pair/NOPE-P1')
    assert "No coupling job is named 'NOPE-P1'" in _text(page) and last is None
    # the job name is percent-decoded from the path
    assert _route(app, client, '/pair/P1%2DP2')[1] == 'P1-P2'


def test_sidebar_follows_the_url(app_client):
    app, client = app_client
    keys = ('status', 'jobs', 'search', 'matrix', 'j')
    res = _dispatch(app, client, 'nav_state', ['/pair/P1-P2/j', '?i=A3&j=B5', 'P1-P2', None])
    assert [res[f"nav-{k}"]['active'] for k in keys] == [False, False, False, False, True]
    assert (res['nav-matrix']['href'], res['nav-j']['href']) == ('/pair/P1-P2', '/pair/P1-P2/j')
    res = _dispatch(app, client, 'nav_state', ['/', '', None, None])
    assert [res[f"nav-{k}"]['active'] for k in keys] == [True, False, False, False, False]
    assert (res['nav-matrix']['href'], res['nav-j']['href']) == ('/pair', '/pair?show=j')
    assert res['nav-jobs']['href'] == '/jobs/couplings'
    assert _dispatch(app, client, 'nav_state', ['/pair', '?show=j', None, None])['nav-j']['active']


def test_status_page(app_client):
    app, client = app_client
    page, _, _ = _route(app, client, '/status')
    text = _text(page)
    assert '75.0%' in text and '66.7%' in text and '4 of 6 pairs' in text
    assert 'job7' in text and 'Not started' in text
    # read once per page load: no timer, no refresh button
    assert 'Counted at' in text and 'reload the page to update' in text
    assert not any(c['type'] == 'Interval' or c['type'] == 'Button' for c in _walk(page))


def test_finished_jobs_page(app_client):
    app, client = app_client
    page, _, _ = _route(app, client, '/jobs/couplings')
    text = _text(page)
    assert 'Rows 1–3 of 3' in text
    assert text.index('P1-P2') < text.index('P1-P3') < text.index('P2-P3')     # log LR, highest first
    table = next(c for c in _walk(page) if c['type'] == 'Table')
    assert (table['props']['striped'], table['props']['bordered'], table['props']['hover']) == \
        (True, False, True)
    thead, tbody = table['props']['children']
    headers = [_text(th).strip() for th in thead['props']['children'][0]['props']['children']]
    assert headers[-4:] == ['P contact', 'Raw loglr', 'Confident', 'High Precision Hit']
    first = [_text(td).strip() for td in tbody['props']['children'][0]['props']['children']]
    assert first[0] == 'P1-P2' and first[-4:] == ['0.7000', '5.00', 'Yes', 'Yes']
    assert {_text(tr['props']['children'][-1]).strip() for tr in tbody['props']['children']} == {'Yes', 'No'}
    links = _hrefs(page)
    assert '/pair/P1-P2' in links and '/search?q=P1' in links
    # the sorted column's header flips its direction; another starts at its default
    assert '/jobs/couplings?sort=log_lr_raw&dir=asc' in links
    assert '/jobs/couplings?sort=name&dir=asc' in links
    text = _text(_route(app, client, '/jobs/couplings', '?sort=name&dir=desc')[0])
    assert text.index('P2-P3') < text.index('P1-P3') < text.index('P1-P2')
    text = _text(_route(app, client, '/jobs/couplings', '?status=FAILED')[0])
    assert 'P1-Q9-2' in text and 'P1-P2' not in text
    text = _text(_route(app, client, '/jobs/couplings', '?hits=1')[0])
    assert 'P1-P2' in text and 'P1-P3' not in text
    page, _, title = _route(app, client, '/jobs/alignments')
    assert title.startswith('Finished alignment jobs')
    assert {'/search?q=P1', '/search?q=P2', '/search?q=P3'} <= set(_hrefs(page))


def test_finished_jobs_controls_write_the_url(app_client):
    app, client = app_client
    # inputs: status, min P contact, min Beff/L, confident, hits, rows, page, Go clicks, Enter
    # in the page box; state: the page box, the number of pages, the URL
    res = _dispatch(app, client, 'jobs_navigate', ['FAILED', None, None, False, False, '50', 2, 0, None],
                    [None, 5, '/jobs/couplings', '?sort=name&dir=asc&page=2'], changed=['jobs-status.value'])
    assert res['url']['href'] == '/jobs/couplings?sort=name&dir=asc&status=FAILED'   # back to page 1
    res = _dispatch(app, client, 'jobs_navigate', ['DONE', None, None, False, False, '50', 3, 0, None],
                    [None, 5, '/jobs/couplings', '?sort=name&dir=asc'], changed=['jobs-pagination.active_page'])
    assert res['url']['href'] == '/jobs/couplings?sort=name&dir=asc&page=3'
    res = _dispatch(app, client, 'jobs_navigate', ['DONE', 0.5, 2.4, True, True, '100', 3, 0, None],
                    [None, 5, '/jobs/couplings', '?page=3'], changed=['jobs-hits.value'])
    assert res['url']['href'] == '/jobs/couplings?size=100&pcontact=0.5&beffl=2.4&confident=1&hits=1'
    assert _dispatch(app, client, 'jobs_navigate', ['DONE', None, None, False, False, '50', 1, 0, None],
                     [None, 5, '/jobs/couplings', ''], changed=['jobs-status.value']) is None


def test_finished_jobs_page_box(app_client):
    app, client = app_client
    url = ['/jobs/couplings', '?sort=name&dir=asc&page=2']
    def go(clicks, submit, box):
        res = _dispatch(app, client, 'jobs_navigate', ['DONE', None, None, False, False, '50', 2, clicks, submit],
                        [box, 5] + url, changed=['jobs-goto.n_submit'])
        return res and res['url']['href']
    assert go(0, 1, 4) == '/jobs/couplings?sort=name&dir=asc&page=4'        # Enter
    assert go(1, None, '4') == '/jobs/couplings?sort=name&dir=asc&page=4'   # the button
    assert go(0, 1, 99) == '/jobs/couplings?sort=name&dir=asc&page=5'       # past the end: the last
    assert go(0, 1, 0) == '/jobs/couplings?sort=name&dir=asc'               # before the start: the first
    assert go(0, None, 4) is None                                           # typed, not sent
    assert go(0, 1, None) is None
    page, _, _ = _route(app, client, '/jobs/couplings', '?size=25')
    assert _find(page, 'jobs-goto')['props']['placeholder'] == '1–1' and 'listed at' in _text(page)


def test_rendering_a_page_does_not_navigate(app_client):
    # When the router renders a page anew, Dash fires its control callbacks with
    # every input marked changed. That must leave the URL alone, or the page
    # would jump away from itself (it once sent page 2 straight back to page 1).
    app, client = app_client
    inputs = ['jobs-status.value', 'jobs-min-pcontact.value', 'jobs-min-beffl.value', 'jobs-confident.value',
              'jobs-hits.value', 'jobs-size.value', 'jobs-pagination.active_page',
              'jobs-goto-go.n_clicks', 'jobs-goto.n_submit']
    assert _dispatch(app, client, 'jobs_navigate', ['DONE', None, 0.5, True, False, '50', 2, 0, None],
                     [None, 5, '/jobs/couplings', '?beffl=0.5&confident=1&sort=name&dir=asc&page=2'],
                     changed=inputs) is None
    assert _dispatch(app, client, 'search_go', [0, None], ['', ''],
                     changed=['search-button.n_clicks', 'search-input.n_submit']) is None
    assert _dispatch(app, client, 'pair_open', [0, None], [None, 'matrix'],
                     changed=['pair-open.n_clicks', 'pair-input.n_submit']) is None
    assert _dispatch(app, client, 'j_navigate', [0, None, None], ['A', 3, 'B', 5, '/pair/P1-P2/j', ''],
                     changed=['j-show.n_clicks', 'j-res-i.n_submit', 'j-res-j.n_submit']) is None


def test_finished_jobs_filters(app_client):
    app, client = app_client
    page, _, _ = _route(app, client, '/jobs/couplings', '?beffl=2.4&confident=1')
    text = _text(page)
    assert 'P1-P2' in text and 'P2-P3' in text and 'P1-P3' not in text and 'Rows 1–2 of 2' in text
    # the controls show the filters the URL holds
    assert _find(page, 'jobs-min-beffl')['props']['value'] == 2.4
    assert _find(page, 'jobs-confident')['props']['value'] is True
    assert _find(page, 'jobs-hits')['props']['value'] is False
    text = _text(_route(app, client, '/jobs/couplings', '?beffl=2.6&pcontact=0.001')[0])
    assert 'P2-P3' in text and 'P1-P2' not in text


def test_finished_jobs_are_remembered(app_client):
    app, client = app_client
    # viewing a finished-jobs page records its query for its kind
    memory = _dispatch(app, client, 'remember_jobs', ['/jobs/couplings', '?sort=name&dir=asc&page=2'],
                       [None])['jobs-memory']['data']
    assert memory == {'last': 'couplings', 'couplings': 'sort=name&dir=asc&page=2'}
    memory = _dispatch(app, client, 'remember_jobs', ['/jobs/alignments', '?status=FAILED'],
                       [memory])['jobs-memory']['data']
    assert memory == {'last': 'alignments', 'couplings': 'sort=name&dir=asc&page=2', 'alignments': 'status=FAILED'}
    # other pages leave it alone, and so does the same view again
    assert _dispatch(app, client, 'remember_jobs', ['/pair/P1-P2', ''], [memory]) is None
    assert _dispatch(app, client, 'remember_jobs', ['/jobs/alignments', '?status=FAILED'], [memory]) is None
    # the sidebar leads back to the last view, and each kind's tab to that kind's view
    res = _dispatch(app, client, 'nav_state', ['/pair/P1-P2', '', 'P1-P2', memory])
    assert res['nav-jobs']['href'] == '/jobs/alignments?status=FAILED'
    page, _, _ = _route(app, client, '/jobs/alignments', '?status=FAILED', memory)
    assert '/jobs/couplings?sort=name&dir=asc&page=2' in _hrefs(page)
    # the browser keeps the scroll position of each view
    assert 'mv-scroll:' in client.get('/').get_data(as_text=True)


def test_search_page(app_client):
    app, client = app_client
    page, _, _ = _route(app, client, '/search', '?q=P2+P1')
    text = _text(page)
    assert 'Alignment jobs 2' in text and 'Coupling jobs 1' in text
    assert '/pair/P1-P2' in _hrefs(page)
    assert _find(page, 'search-input')['props']['value'] == 'P2 P1'
    text = _text(_route(app, client, '/search', '?q=p2+p1')[0])
    assert 'matched loosely' in text and '→ P2 (in another case)' in text
    res = _dispatch(app, client, 'search_go', [1, None], ['P2,  P1', ''], changed=['search-button.n_clicks'])
    assert res['url']['href'] == '/search?q=P2+P1'
    assert _dispatch(app, client, 'search_go', [None, 1], ['P2 P1', '?q=P2+P1'],
                     changed=['search-input.n_submit']) is None


def test_open_a_pair(app_client):
    app, client = app_client
    page, _, _ = _route(app, client, '/pair', '?show=j')
    assert _find(page, 'pair-target')['props']['data'] == 'j'
    assert '/pair/P1-P2/j' in _hrefs(page)                      # quick picks open the J matrix
    res = _dispatch(app, client, 'pair_open', [1, None], ['P2 P1', 'j'], changed=['pair-open.n_clicks'])
    assert res['url']['href'] == '/pair/P1-P2/j'
    res = _dispatch(app, client, 'pair_open', [None, 1], ['P1', 'matrix'], changed=['pair-input.n_submit'])
    assert 'url' not in res and '3 coupling jobs' in _text(res['pair-message']['children'])


def test_coupling_matrix_page(app_client, store):
    app, client = app_client
    page, last, title = _route(app, client, '/pair/P1-P2')
    assert last == 'P1-P2' and title.startswith('P1-P2 · coupling matrix')
    heat = _find(page, 'pair-heatmap')['props']['figure']['data'][0]
    assert heat['type'] == 'heatmap'
    assert heat['y'] == [c + 1 for c in SAVED['P1']] and heat['x'] == [c + 1 for c in SAVED['P2']]
    ra, rb, _ = PLANTED
    assert f"/pair/P1-P2/j?i=A{ra}&j=B{rb}" in _hrefs(page)    # top pairs open their J matrix
    assert f"A:{SEQUENCES['P1'][ra - 1]}{ra}" in _text(page)     # with the query residue letters
    # the inter-protein block's colours bend at its own HEATMAP_TOP_PAIRS-th strongest pair
    cut = WebviewAnalyzer.KthStrongestScore(store.LoadPair('P1-P2').CouplingBlock('inter'), HEATMAP_TOP_PAIRS)
    scale = ScoreScale(heat['zmax'], cut)
    assert heat['colorscale'] == scale.Colorscale()
    assert ('strongest residue pairs' in _text(page)) == (scale.cut is not None)
    page, _, _ = _route(app, client, '/pair/P1-P2', '?view=full&scale=norm')
    # the full matrix: its strongest pairs take the darker 80% of the colours, the bar shows it
    fig = _find(page, 'pair-heatmap')['props']['figure']
    heat, bar = fig['data'][0], fig['data'][1]['marker']
    cut = WebviewAnalyzer.KthStrongestScore(store.LoadPair('P1-P2').CouplingBlock('full', normalized=True),
                                            HEATMAP_TOP_PAIRS, symmetric=True)
    scale = ScoreScale(heat['zmax'], cut)
    assert scale.cut is not None and heat['colorscale'] == scale.Colorscale() and not heat['showscale']
    assert bar['showscale'] and bar['colorbar']['tickvals'][1] == pytest.approx(0.2)
    assert 'EVcomplex' in json.dumps(bar['colorbar'])
    assert f"the {HEATMAP_TOP_PAIRS} strongest residue pairs" in _text(page)
    assert _find(page, 'heatmap-meta')['props']['data'] == {'name': 'P1-P2', 'view': 'full',
                                                            'normalized': True, 'factor': [1, 1]}
    assert (_find(page, 'pair-view')['props']['value'], _find(page, 'pair-scale')['props']['value']) == \
        ('full', 'norm')
    page, last, _ = _route(app, client, '/pair/P1-Q9-2')
    assert 'no stored coupling score' in _text(page) and last == 'P1-Q9-2'


def test_pair_pages_are_cached(tmp_path):
    """A pair page is drawn once per URL and database row; a failed load is not kept."""
    root = tmp_path / 'demo'
    config = build_project(root)
    store = ProjectStore(load_webview_config(config, system_config=str(root / 'system.yml')))
    loads = []
    load_pair = store.LoadPair
    store.LoadPair = lambda name: loads.append(name) or load_pair(name)
    app = create_app(store)
    client = app.server.test_client()

    first = _route(app, client, '/pair/P1-P2')
    assert _route(app, client, '/pair/P1-P2') == first and loads == ['P1-P2']
    _route(app, client, '/pair/P1-P2', '?view=full')         # another view is drawn
    _route(app, client, '/pair/P1-P2/j')
    _route(app, client, '/pair/P1-P2/j')
    assert loads == ['P1-P2'] * 3

    with sqlite3.connect(root / 'job_db.sqlite3') as conn:   # rescored: drawn again
        conn.execute("UPDATE couplings SET pcontact = 0.123 WHERE name = 'P1-P2'")
    page, _, _ = _route(app, client, '/pair/P1-P2')
    assert loads == ['P1-P2'] * 4 and '0.1230' in _text(page)

    _route(app, client, '/pair/P1-Q9-2')                        # no score: never kept
    _route(app, client, '/pair/P1-Q9-2')
    assert loads.count('P1-Q9-2') == 2


def test_search_results_are_cached(tmp_path):
    """A search is run once per listing; reading the listing again runs it anew."""
    root = tmp_path / 'demo'
    config = build_project(root)
    store = ProjectStore(load_webview_config(config, system_config=str(root / 'system.yml')),
                         listing_max_age=0)
    searches = []
    search = store.Search
    store.Search = lambda text, **kw: searches.append(text) or search(text, **kw)
    app = create_app(store)
    client = app.server.test_client()
    first = _route(app, client, '/search', '?q=P1')
    assert _route(app, client, '/search', '?q=P1') == first and searches == ['P1']
    _route(app, client, '/search', '?q=P1+P2')
    assert searches == ['P1', 'P1 P2']
    with closing(sqlite3.connect(root / 'job_db.sqlite3')) as conn, conn:
        conn.execute("UPDATE couplings SET status = ? WHERE name = 'P1-P3'", (STATUS['FAILED'],))
    _route(app, client, '/status')                 # waits for the listings to be read again
    page, _, _ = _route(app, client, '/search', '?q=P1')
    assert searches == ['P1', 'P1 P2', 'P1'] and 'Failed' in _text(page)


def test_coupling_matrix_controls_write_the_url(app_client):
    app, client = app_client
    res = _dispatch(app, client, 'pair_navigate', ['full', 'raw'], ['/pair/P1-P2', ''],
                    changed=['pair-view.value'])
    assert res['url']['href'] == '/pair/P1-P2?view=full'
    ra, rb, _ = PLANTED
    meta = {'name': 'P1-P2', 'view': 'full', 'normalized': False, 'factor': [1, 1]}
    click = {'points': [{'x': LENGTHS['P1'] + rb, 'y': ra}]}
    res = _dispatch(app, client, 'heatmap_go', [click], [meta], changed=['pair-heatmap.clickData'])
    assert res['url']['href'] == f"/pair/P1-P2/j?i=A{ra}&j=B{rb}"


def _array(value):
    """A figure array as it reaches the browser: a list, or plotly's base64 typed array."""
    if isinstance(value, dict):
        shape = [int(n) for n in str(value['shape']).split(',')]
        return np.frombuffer(base64.b64decode(value['bdata']), dtype=value['dtype']).reshape(shape)
    return np.asarray(value, dtype=float)


def _absent(tree, id_):
    return not any(c['props'].get('id') == id_ for c in _walk(tree))


def test_j_matrix_page(app_client):
    app, client = app_client
    ra, rb, _ = PLANTED
    page, last, _ = _route(app, client, '/pair/P1-P2/j', f"?i=A{ra}&j=B{rb}")
    assert last == 'P1-P2' and 'ynthetic' not in _text(page) and _absent(page, 'j-missing')
    fig = _find(page, 'j-heatmap')['props']['figure']
    i, j = J_KEPT['P1-P2'][0]
    z = _array(fig['data'][0]['z'])
    assert z.shape == (21, 21) and np.allclose(z, j_block('P1-P2', i, j).astype(float), atol=1e-4)
    assert fig['layout']['title']['text'] == f"J(A:{SEQUENCES['P1'][ra - 1]}{ra}, B:{SEQUENCES['P2'][rb - 1]}{rb})"
    assert fig['data'][1]['x'] == [SEQUENCES['P2'][rb - 1]]      # the query residues, outlined
    assert 'table-active' in json.dumps(page)                     # its row among the top pairs
    # without residues in the URL: the strongest inter-protein pair
    page, _, _ = _route(app, client, '/pair/P1-P2/j')
    assert (_find(page, 'j-res-i')['props']['value'], _find(page, 'j-res-j')['props']['value']) == (ra, rb)
    assert 'residues 1..12' in _text(_route(app, client, '/pair/P1-P2/j', f"?i=A99&j=B{rb}")[0])
    assert 'Name both residues' in _text(_route(app, client, '/pair/P1-P2/j', '?i=Z1&j=B2')[0])
    assert 'pick two different residues' in _text(_route(app, client, '/pair/P1-P2/j', '?i=A2&j=A2')[0])
    res = _dispatch(app, client, 'j_navigate', [1, None, None], ['A', ra, 'B', rb, '/pair/P1-P2/j', ''],
                    changed=['j-show.n_clicks'])
    assert res['url']['href'] == f"/pair/P1-P2/j?i=A{ra}&j=B{rb}"


def test_j_matrix_page_of_a_residue_pair_not_kept(app_client):
    """The record holds no J for A1-B1: all NaN, so the page warns and draws zeros."""
    app, client = app_client
    page, _, _ = _route(app, client, '/pair/P1-P2/j', '?i=A1&j=B1')
    assert 'This may be an empty matrix' in _text(_find(page, 'j-missing'))
    fig = _find(page, 'j-heatmap')['props']['figure']
    z = _array(fig['data'][0]['z'])
    assert z.shape == (21, 21) and not z.any()
    assert fig['layout']['title']['text'].endswith('· not stored')
    assert 'Frobenius norm without gaps not stored' in _text(page)


def test_j_matrix_page_without_a_j_record(tmp_path):
    root = tmp_path / 'demo'
    config = build_project(root)
    store = ProjectStore(load_webview_config(config, system_config=str(root / 'system.yml')))
    app = create_app(store)
    client = app.server.test_client()
    # the older-pipeline pair keeps no J: a message, no matrix
    page, _, _ = _route(app, client, '/pair/P2-P3/j')
    assert 'No J matrix is stored for this pair' in _text(page) and _absent(page, 'j-heatmap')
    # the row names a J shard that is not here
    shard = root / 'ecs' / 'couplings_J_000.msv'
    shard.rename(root / 'moved.msv')
    page, _, _ = _route(app, client, '/pair/P1-P3/j')
    assert 'couplings_J_000.msv, which is not in' in _text(page) and _absent(page, 'j-heatmap')
    # that page is not kept: with the shard back, the matrix shows
    (root / 'moved.msv').rename(shard)
    assert not _absent(_route(app, client, '/pair/P1-P3/j')[0], 'j-heatmap')
    # a row pointing at another pair's record
    with closing(sqlite3.connect(root / 'job_db.sqlite3')) as conn, conn:
        conn.execute("UPDATE couplings SET (J_offset, J_len) = (SELECT J_offset, J_len FROM couplings "
                     "WHERE name = 'P1-P3') WHERE name = 'P1-P2'")
    page, _, _ = _route(app, client, '/pair/P1-P2/j')
    assert "belongs to 'P1-P3', not 'P1-P2'" in _text(page) and _absent(page, 'j-heatmap')
