"""`ComplexAnalyzer.IsSharedSource`: the shared-source line in the couplings.

A pair whose concatenated alignment glues a sequence to itself couples position
p of one protein to the position of the other that came from the same residue of
that sequence. Those sit at a constant column offset, stepping only where the
two copies differ by an indel, so the inter-protein block carries a straight
line instead of an interface patch. These tests build blocks with and without
such a line and check what the test makes of them, including the cases that
must NOT be flagged: noise of any size, compact patches, a hub residue, and
genuine contact lines too short to be told apart from strand pairing.
"""
import numpy as np
import pandas as pd
import pytest

from massivora.analyzer import ComplexAnalyzer

ROWS, COLS = 120, 150


def _analyzer(block):
    """A ComplexAnalyzer holding `block` as its inter-protein couplings."""
    a = ComplexAnalyzer.__new__(ComplexAnalyzer)
    a.interprotein_couplings = pd.DataFrame(np.asarray(block, dtype=np.float32))
    return a


def _noise(rows=ROWS, cols=COLS, seed=0):
    return np.random.default_rng(seed).normal(0, 0.2, (rows, cols)).astype(np.float32)


def _with_line(offset, rows=ROWS, cols=COLS, seed=0, strength=3.0, length=None, start=0,
               steps=()):
    """Noise plus a line of strong couplings at a column offset that moves by
    `shift` from row `row` on, for each (row, shift) in `steps`."""
    block = _noise(rows, cols, seed)
    drawn = 0
    for i in range(start, rows):
        j = i + offset + sum(shift for row, shift in steps if i >= row)
        if 0 <= j < cols:
            block[i, j] += strength
            drawn += 1
            if length is not None and drawn >= length:
                break
    return block


# -- the line is found, wherever it sits ---------------------------------------

@pytest.mark.parametrize('offset', [0, 1, 30, -40, 120])
def test_a_line_at_any_offset_is_flagged(offset):
    assert _analyzer(_with_line(offset)).IsSharedSource()


def test_indels_do_not_break_the_line():
    """The two queries meet the shared sequence through their own alignments, so
    the offset steps by a column or a few where one copy has an indel."""
    block = _with_line(25, steps=[(35, 1), (65, 2), (95, 3)])
    assert _analyzer(block).IsSharedSource()


def test_a_line_over_part_of_the_block_is_still_flagged():
    """A shared signal peptide or a shared domain touches only part of the pair."""
    assert _analyzer(_with_line(10, length=30)).IsSharedSource()


def test_a_weak_line_is_still_flagged():
    assert _analyzer(_with_line(30, strength=0.6)).IsSharedSource()


def test_a_line_beside_a_stronger_interface_is_flagged():
    block = _with_line(30)
    block[40:52, 5:17] += 6.0
    assert _analyzer(block).IsSharedSource()


def test_two_lines_are_flagged():
    block = _with_line(30)
    block[np.arange(60, 110), np.arange(60, 110) - 50] += 3.0
    assert _analyzer(block).IsSharedSource()


def test_nan_cells_never_win():
    """A baseline parsed from CSV leaves absent residue pairs NaN; they must not
    be read as the strongest couplings, nor hide the line."""
    block = _with_line(12)
    block[:, :20] = np.nan
    assert _analyzer(block).IsSharedSource()


# -- what must not be flagged ---------------------------------------------------

@pytest.mark.parametrize('size', [6, 10, 14, 30])
def test_an_interface_patch_is_not_flagged(size):
    """A square patch has as many strong neighbours across the diagonal as along it."""
    block = _noise()
    block[40:40 + size, 60:60 + size] += 3.0
    assert not _analyzer(block).IsSharedSource()


def test_two_separate_patches_are_not_flagged():
    block = _noise()
    block[20:26, 100:106] += 3.0
    block[80:86, 20:26] += 3.0
    assert not _analyzer(block).IsSharedSource()


def test_a_hub_residue_is_not_flagged():
    """One residue coupled to everything is a stripe, which has no diagonal direction."""
    block = _noise()
    block[37, :] += 3.0
    assert not _analyzer(block).IsSharedSource()


@pytest.mark.parametrize('rows,cols', [(8, 9), (16, 16), (20, 20), (30, 25), (120, 150),
                                       (400, 300)])
def test_noise_alone_is_not_flagged_at_any_size(rows, cols):
    """The old band test flagged 15% of 20x20 noise blocks; small blocks need no
    special case here."""
    for seed in range(20):
        assert not _analyzer(_noise(rows, cols, seed=seed)).IsSharedSource()


@pytest.mark.parametrize('length', [6, 8, 12])
def test_a_short_genuine_line_is_not_flagged(length):
    """Parallel strand pairing across an interface is a genuine line of a few
    residues; a line needs about 15 cells before it is flagged."""
    assert not _analyzer(_with_line(40, length=length, start=50)).IsSharedSource()


def test_twenty_cells_are_enough():
    assert _analyzer(_with_line(10, length=20)).IsSharedSource()


def test_a_coiled_coil_is_not_flagged():
    """A parallel coiled coil couples only its a and d positions, every 3-4 residues."""
    block = _noise()
    for i in range(42):
        if i % 7 in (0, 3):
            block[20 + i, 40 + i] += 3.0
    assert not _analyzer(block).IsSharedSource()


# -- the edges ------------------------------------------------------------------

@pytest.mark.parametrize('shape', [(1, 50), (50, 1), (1, 1)])
def test_a_block_one_residue_wide_holds_no_line(shape):
    assert not _analyzer(np.ones(shape, dtype=np.float32)).IsSharedSource()


def test_a_constant_block_is_not_flagged():
    """Ties are taken whole, so they fall on both diagonals alike."""
    assert not _analyzer(np.zeros((40, 50), dtype=np.float32)).IsSharedSource()


def test_an_empty_block_raises():
    a = _analyzer(np.zeros((0, 0), dtype=np.float32))
    with pytest.raises(RuntimeError, match='No interprotein couplings'):
        a.IsSharedSource()


def test_an_all_nan_block_raises():
    a = _analyzer(np.full((10, 10), np.nan, dtype=np.float32))
    with pytest.raises(RuntimeError, match='No interprotein couplings'):
        a.IsSharedSource()


def test_it_reads_the_block_through_the_normal_route():
    """Built the way the executors build it: a full score matrix, a chain A
    length and the kept columns."""
    rng = np.random.default_rng(11)
    la, lb = 40, 50
    full = rng.normal(0, 0.2, (la + lb, la + lb)).astype(np.float32)
    full = (full + full.T) / 2
    for i in range(la):                    # a line through the inter-protein block
        if i + 5 < lb:
            full[i, la + i + 5] = full[la + i + 5, i] = 3.0
    saved = [list(range(la)), list(range(lb))]
    a = ComplexAnalyzer(full, saved_columns=saved, chainA_length=la, EC_threshold=0)
    assert a.IsSharedSource()
