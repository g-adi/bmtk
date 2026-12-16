"""Tests for BioNet's PtrVector-based extracellular code paths (xstim, comsol and ecp).

NEURON 9 removed PtrVector.ptr_update_callback(), which BioNet used to keep its pointers to e_extracellular and
i_membrane_ up to date. These tests run on any NEURON version, in the order in which BioSimulator runs these steps, and
check that:
  - BioCell.setup_xstim() works;
  - XStimMod and ComsolMod, and EcpMod's pointer setup, point their PtrVectors at the cells, both when finitialize runs
    after the module is initialized (a normal run) and when it does not (BioSimulator(start_from_state=True), which
    uses continuerun()), and that each segment has its own value after the first time steps;
  - with set_nrn_mechanisms=False, XStimMod and ComsolMod can be initialized before the extracellular mechanism is
    inserted, and set the pointers at finitialize; and ComsolMod also works when the cells have the mechanism before the
    simulator starts (on NEURON 8.2.7 the ptr_update_callback then never runs);
  - PtrVector entries, once set, stay valid when NEURON grows its storage and re-initializes;
  - on NEURON 8, the start_from_state cases also work in a fresh process, where NEURON (8.2.7 here) reallocates its
    storage at the first time step and the ptr_update_callback re-points the entries.
"""
import gc
import os
import subprocess
import sys
import tempfile

import numpy as np
import pytest

try:
    from conftest import MORPH_DIR, nrn_installed
except (ModuleNotFoundError, ImportError):
    from .conftest import MORPH_DIR, nrn_installed

pytestmark = pytest.mark.skipif(not nrn_installed, reason='NEURON is not installed')

RORB_SWC_PATH = os.path.join(MORPH_DIR, 'rorb_480169178_morphology.swc')
has_ptr_update_callback = False

if nrn_installed:
    import neuron
    from neuron import h
    from bmtk.simulator.bionet import biosimulator
    from bmtk.simulator.bionet.biocell import BioCell
    from bmtk.simulator.bionet.morphology import Morphology
    from bmtk.simulator.bionet.modules import xstim as xstim_module
    from bmtk.simulator.bionet.modules.comsol import ComsolMod
    from bmtk.simulator.bionet.modules.ecp import EcpMod

    has_ptr_update_callback = hasattr(h.PtrVector(1), 'ptr_update_callback')  # NEURON 8

    class ExtracellularTestCell(BioCell):
        """A real BioCell (Biophys1 template, bundled RORB morphology) without a network: only the parts used by the
        extracellular code paths are set up. Every section gets `nseg` segments."""
        def __init__(self, swc_path=RORB_SWC_PATH, nseg=1):
            self._hobj = h.Biophys1(swc_path)
            for sec in self._hobj.all:
                sec.nseg = nseg
            self._morphology = Morphology(self._hobj)
            self._BioCell__extracellular_mech = False

        @property
        def seg_coords(self):
            return self._morphology.seg_coords


class MockSim(object):
    """The parts of BioSimulator that the extracellular modules use, for a single cell with gid 0."""
    def __init__(self, cell, dt=0.025):
        self.dt = dt
        self.h = h
        self.biophysical_gids = [0]
        self.local_gids = [0]
        self.net = self
        self._cell = cell

    def get_cell_gid(self, gid):
        return self._cell

    def get_local_cells(self):
        return {0: self._cell}


def _counts():
    return sum(1 for _ in h.allsec()), int(h.List('FInitializeHandler').count())


@pytest.fixture
def cell():
    gc.collect()  # count only what is still referenced: earlier tests may leave cells for the garbage collector
    before = _counts()
    c = ExtracellularTestCell(nseg=3)
    yield c
    # Free the cell completely: a leftover cell would be simulated by every later h.run(), and would change which
    # section is the currently accessed one. Break the references first (on NEURON 8 the PtrVector callbacks reference
    # the cell), then collect.
    c.ptr2e_extracellular = None
    c.im_ptr = None
    c._hobj = None
    c._morphology = None
    del c
    gc.collect()
    after = _counts()
    assert after[0] <= before[0] and after[1] <= before[1], \
        'the test left NEURON objects behind: (sections, FInitializeHandlers) {} before, {} after'.format(before, after)


def _biosimulator_init():
    """What BioSimulator.__init__ does before the modules are initialized: h.stdinit() (here a finitialize), then
    cvode.cache_efficient(1) where PtrVector has ptr_update_callback (NEURON 8). Returns the setting to restore.

    NEURON 8.2.7 accepts cache_efficient only until a setup in the process has seen the extracellular mechanism. After
    that (in this file, from the growth test on) the call has no effect, so the reallocation it causes in a fresh
    BioSimulator run is checked in fresh processes by test_start_from_state_cases_in_a_fresh_nrn8_process."""
    h.finitialize(-70.0)
    if not biosimulator.cache_efficient:
        return None
    previous = int(h.cvode.cache_efficient())
    h.cvode.cache_efficient(1)
    return previous


def _restore_cache_efficient(previous):
    if previous is not None:
        h.cvode.cache_efficient(previous)


def _extra_sections(n, nseg):
    sections = [h.Section(name='ptr_growth_test_%d' % i) for i in range(n)]
    for sec in sections:
        sec.nseg = nseg
        sec.insert('extracellular')
        sec.insert('hh')
    return sections


def segments(c):
    """Segments in the order BioCell's PtrVectors use."""
    return [seg for sec in c.hobj.all for seg in sec]


def e_extracellular(c):
    return np.array([seg.e_extracellular for seg in segments(c)])


def test_setup_xstim(cell):
    cell.setup_xstim()  # must not raise on NEURON 9, where PtrVector has no ptr_update_callback()
    assert cell.ptr2e_extracellular.size() == cell.morphology.nseg
    assert all(sec.has_membrane('extracellular') for sec in cell.hobj.all)


def test_ptrvector_entries_survive_memory_growth(cell):
    # The entries are set once and never re-set here. On NEURON 9 they are data handles, and the extra sections move
    # this cell's rows in NEURON's storage, so stale entries would be detected. On NEURON 8 the storage does not move
    # here (cache_efficient is off), so the check is meaningful on NEURON 9.
    extra = []
    try:
        cell.setup_xstim()
        h.finitialize(-70.0)
        cell.set_ptr2e_extracellular()
        extra.extend(_extra_sections(30, nseg=11))
        h.finitialize(-70.0)
        vals = np.arange(cell.morphology.nseg, dtype=float) + 1.0
        cell.set_e_extracellular(h.Vector(vals))
        assert np.array_equal(e_extracellular(cell), vals)
        stray = [seg.e_extracellular for sec in extra for seg in sec if seg.e_extracellular != 0.0]
        assert not stray
    finally:
        del extra[:]


@pytest.mark.parametrize('finitialize_after_initialize', [True, False])
def test_xstim_module_applies_field(cell, finitialize_after_initialize):
    p05 = cell.seg_coords.p05
    # A single-point electrode 200 um beyond the cell and a DC waveform, so every segment gets a different potential.
    electrode = (p05[0].max() + 200.0, p05[1].mean(), p05[2].mean())
    waveform = {'shape': 'dc', 'del': 0.0, 'amp': 0.05, 'dur': 1.0e9}
    # XStimCollector (develop) is a process-wide singleton that counts XStimMod instances; start from a fresh one.
    collector = getattr(xstim_module, 'XStimCollector', None)
    if collector is not None:
        collector._instance, collector._nxstims = None, 0
    mod, previous = None, None
    with tempfile.TemporaryDirectory() as tmp:
        positions_file = os.path.join(tmp, 'electrode.csv')
        with open(positions_file, 'w') as f:
            f.write('ip pos_x pos_y pos_z rotation_x rotation_y rotation_z\n')
            f.write('0 {} {} {} 0.0 0.0 0.0\n'.format(*electrode))
        try:
            sim = MockSim(cell)
            previous = _biosimulator_init()
            mod = xstim_module.XStimMod(positions_file=positions_file, waveform=waveform)
            mod.initialize(sim)
            if finitialize_after_initialize:
                h.finitialize(-70.0)  # h.run(); with start_from_state=True, BioSimulator uses continuerun() instead
            h.fadvance()  # every time step is fadvance(), then the modules' step()
            mod.step(sim, 0)
            expected = mod._electrode.get_vext(0)
            got = e_extracellular(cell)
            assert np.all(got != 0.0)
            assert len(np.unique(got)) > 1
            assert np.array_equal(got, np.asarray(expected, dtype=float))
        finally:
            if mod is not None:
                mod._fih = None  # breaks the module -> handler -> closure -> module cycle
            if collector is not None:
                collector._instance, collector._nxstims = None, 0
            _restore_cache_efficient(previous)


def _write_stationary_comsol(path, coef, lo, hi):
    """A COMSOL text export (8 metadata lines, a header row split by 3+ spaces, then 'x y z V' rows) of the linear field
    V = c0 + c1*x + c2*y + c3*z (mV) at the 8 corners of a box that contains the cell. Linear interpolation of a linear
    field is exact, so every segment has a known, different potential."""
    lines = ['% Model:              test.mph', '% Version:            COMSOL 6.0', '% Date:               n/a',
             '% Dimension:          3', '% Nodes:              8', '% Expressions:        1',
             '% Description:        Electric potential', '% Length unit:        um',
             '% x                       y                        z                        V (mV)']
    for x in (lo[0], hi[0]):
        for y in (lo[1], hi[1]):
            for z in (lo[2], hi[2]):
                lines.append('{}   {}   {}   {}'.format(x, y, z, coef[0] + coef[1] * x + coef[2] * y + coef[3] * z))
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


@pytest.mark.parametrize('finitialize_after_initialize', [True, False])
def test_comsol_module_applies_potentials(cell, finitialize_after_initialize):
    p05 = cell.seg_coords.p05
    lo, hi = p05.min(axis=1) - 100.0, p05.max(axis=1) + 100.0
    coef = (1.0, 2.0e-3, -1.0e-3, 5.0e-4)
    mod, previous = None, None
    with tempfile.TemporaryDirectory() as tmp:
        comsol_file = os.path.join(tmp, 'stat.txt')
        waveform_file = os.path.join(tmp, 'waveform.csv')
        _write_stationary_comsol(comsol_file, coef, lo, hi)
        with open(waveform_file, 'w') as f:
            f.write('time amplitude\n0.0 1.0\n100.0 1.0\n')
        try:
            sim = MockSim(cell)
            previous = _biosimulator_init()
            mod = ComsolMod(comsol_files=comsol_file, waveforms=waveform_file, amplitudes=2.0)
            mod.initialize(sim)
            if finitialize_after_initialize:
                h.finitialize(-70.0)  # h.run(); with start_from_state=True, BioSimulator uses continuerun() instead
            h.fadvance()
            mod.step(sim, 1)
        finally:
            if mod is not None:
                mod._fih = None  # breaks the module -> handler -> closure -> module cycle
            _restore_cache_efficient(previous)

    got = e_extracellular(cell)
    # potential at each segment centre x waveform 1.0 x amplitude 2.0; all zeros means the potentials were not applied
    expected = 2.0 * (coef[0] + coef[1] * p05[0] + coef[2] * p05[1] + coef[3] * p05[2])
    assert np.all(got != 0.0)
    assert np.allclose(got, expected, rtol=1e-9, atol=0.0)


@pytest.mark.parametrize('finitialize_after_initialize', [True, False])
def test_ecp_module_reads_membrane_currents(cell, finitialize_after_initialize):
    p05 = cell.seg_coords.p05
    fast_imem = h.cvode.use_fast_imem()
    mod, stim, previous = None, None, None
    with tempfile.TemporaryDirectory() as tmp:
        positions_file = os.path.join(tmp, 'rec_electrode.csv')
        with open(positions_file, 'w') as f:
            f.write('channel x_pos y_pos z_pos\n')
            f.write('0 {} {} {}\n'.format(p05[0].max() + 50.0, p05[1].mean(), p05[2].mean()))
        try:
            sim = MockSim(cell)
            previous = _biosimulator_init()
            cell.setup_ecp()  # BioSimulator.from_config does this after BioSimulator.__init__
            stim = h.IClamp(cell.hobj.soma[0](0.5))
            stim.delay, stim.dur, stim.amp = 0.0, 1.0e9, 0.5
            mod = EcpMod(tmp_dir=tmp, file_name='ecp.h5', electrode_positions=positions_file)
            mod._calculate_ecp(sim)  # EcpMod.initialize's pointer setup: use_fast_imem(1) and the i_membrane_ pointers
            if finitialize_after_initialize:
                h.finitialize(-70.0)  # h.run(); with start_from_state=True, BioSimulator uses continuerun() instead
            h.fadvance()
            h.fadvance()
            im = cell.get_im()
            expected = np.array([seg.i_membrane_ for seg in segments(cell)])
            assert np.any(expected != 0.0)
            assert np.array_equal(im, expected)
        finally:
            if mod is not None:
                mod._fih1 = None  # breaks the module -> handler -> closure -> module cycle
            h.cvode.use_fast_imem(fast_imem)
            del stim
            _restore_cache_efficient(previous)


def test_xstim_module_defers_pointers_until_mechanism_inserted(cell):
    # set_nrn_mechanisms=False: the extracellular mechanism is inserted by something else, possibly after this module is
    # initialized. initialize() must not fail, and the pointers must be set at finitialize.
    p05 = cell.seg_coords.p05
    electrode = (p05[0].max() + 200.0, p05[1].mean(), p05[2].mean())
    collector = getattr(xstim_module, 'XStimCollector', None)
    if collector is not None:
        collector._instance, collector._nxstims = None, 0
    mod, previous = None, None
    with tempfile.TemporaryDirectory() as tmp:
        positions_file = os.path.join(tmp, 'electrode.csv')
        with open(positions_file, 'w') as f:
            f.write('ip pos_x pos_y pos_z rotation_x rotation_y rotation_z\n')
            f.write('0 {} {} {} 0.0 0.0 0.0\n'.format(*electrode))
        try:
            sim = MockSim(cell)
            previous = _biosimulator_init()
            mod = xstim_module.XStimMod(positions_file=positions_file, waveform={'shape': 'dc', 'del': 0.0, 'amp': 0.05,
                                        'dur': 1.0e9}, set_nrn_mechanisms=False)
            mod.initialize(sim)
            for sec in cell.hobj.all:
                sec.insert('extracellular')
            h.finitialize(-70.0)
            h.fadvance()
            mod.step(sim, 0)
            got = e_extracellular(cell)
            assert np.all(got != 0.0)
            assert np.array_equal(got, np.asarray(mod._electrode.get_vext(0), dtype=float))
        finally:
            if mod is not None:
                mod._fih = None
            if collector is not None:
                collector._instance, collector._nxstims = None, 0
            _restore_cache_efficient(previous)


def test_comsol_module_defers_pointers_until_mechanism_inserted(cell):
    p05 = cell.seg_coords.p05
    lo, hi = p05.min(axis=1) - 100.0, p05.max(axis=1) + 100.0
    coef = (1.0, 2.0e-3, -1.0e-3, 5.0e-4)
    mod, previous = None, None
    with tempfile.TemporaryDirectory() as tmp:
        comsol_file = os.path.join(tmp, 'stat.txt')
        waveform_file = os.path.join(tmp, 'waveform.csv')
        _write_stationary_comsol(comsol_file, coef, lo, hi)
        with open(waveform_file, 'w') as f:
            f.write('time amplitude\n0.0 1.0\n100.0 1.0\n')
        try:
            sim = MockSim(cell)
            previous = _biosimulator_init()
            mod = ComsolMod(comsol_files=comsol_file, waveforms=waveform_file, amplitudes=2.0, set_nrn_mechanisms=False)
            mod.initialize(sim)
            for sec in cell.hobj.all:
                sec.insert('extracellular')
            h.finitialize(-70.0)
            h.fadvance()
            mod.step(sim, 1)
        finally:
            if mod is not None:
                mod._fih = None
            _restore_cache_efficient(previous)
    expected = 2.0 * (coef[0] + coef[1] * p05[0] + coef[2] * p05[1] + coef[3] * p05[2])
    assert np.allclose(e_extracellular(cell), expected, rtol=1e-9, atol=0.0)


def test_comsol_module_with_mechanism_inserted_before_the_simulator(cell):
    # set_nrn_mechanisms=False with cells whose template inserts the extracellular mechanism itself. NEURON 8.2.7
    # then leaves cache_efficient off, nothing reallocates, and the ptr_update_callback never runs: the module must set
    # the pointers.
    p05 = cell.seg_coords.p05
    lo, hi = p05.min(axis=1) - 100.0, p05.max(axis=1) + 100.0
    coef = (1.0, 2.0e-3, -1.0e-3, 5.0e-4)
    for sec in cell.hobj.all:
        sec.insert('extracellular')
    mod, previous = None, None
    with tempfile.TemporaryDirectory() as tmp:
        comsol_file = os.path.join(tmp, 'stat.txt')
        waveform_file = os.path.join(tmp, 'waveform.csv')
        _write_stationary_comsol(comsol_file, coef, lo, hi)
        with open(waveform_file, 'w') as f:
            f.write('time amplitude\n0.0 1.0\n100.0 1.0\n')
        try:
            sim = MockSim(cell)
            previous = _biosimulator_init()
            mod = ComsolMod(comsol_files=comsol_file, waveforms=waveform_file, amplitudes=2.0, set_nrn_mechanisms=False)
            mod.initialize(sim)
            h.finitialize(-70.0)
            h.fadvance()
            mod.step(sim, 1)
        finally:
            if mod is not None:
                mod._fih = None
            _restore_cache_efficient(previous)
    expected = 2.0 * (coef[0] + coef[1] * p05[0] + coef[2] * p05[1] + coef[3] * p05[2])
    assert np.allclose(e_extracellular(cell), expected, rtol=1e-9, atol=0.0)


_FRESH_PROCESS_CASE = """
import os
import sys
sys.path[:] = [sys.argv[1]] + [p for p in sys.path if p]  # the test directory, then the parent's path, not the cwd
import test_extracellular_pointers as t
biosimulator_init, restore_cache_efficient = t._biosimulator_init, t._restore_cache_efficient


def traced_init():
    previous = biosimulator_init()
    print('cache_efficient=%d' % int(t.h.cvode.cache_efficient()), flush=True)
    return previous


def traced_restore(previous):
    print('cache_efficient_before_restore=%d' % int(t.h.cvode.cache_efficient()), flush=True)
    restore_cache_efficient(previous)


t._biosimulator_init, t._restore_cache_efficient = traced_init, traced_restore
print('biosimulator=' + os.path.realpath(t.biosimulator.__file__), flush=True)
getattr(t, sys.argv[2])(t.ExtracellularTestCell(nseg=3), False)
"""


@pytest.mark.skipif(not has_ptr_update_callback, reason='NEURON 8 only (PtrVector.ptr_update_callback)')
def test_start_from_state_cases_in_a_fresh_nrn8_process():
    # On NEURON 8, BioSimulator switches cache_efficient on. At the first setup after the extracellular mechanism is
    # inserted, NEURON (8.2.7 here) switches it off again and reallocates its storage, and the ptr_update_callback must
    # re-point the e_extracellular entries that XStimMod and ComsolMod set at initialize (on 8.2.7 the ECP case passed
    # even without the callback, so it checks only that ECP works in this regime). Once a setup has seen the mechanism,
    # 8.2.7 refuses cache_efficient for the rest of the process, so the tests above run without that reallocation. Run
    # their start_from_state cases in fresh interpreters with this process's import path. Each must import the same
    # BioNet; the test skips unless NEURON accepted cache_efficient and switched it off again during every case.
    here = os.path.dirname(os.path.abspath(__file__))
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(p for p in sys.path if isinstance(p, str) and p))
    imported = 'biosimulator=' + os.path.realpath(biosimulator.__file__)
    failed, reached = [], []
    for name in ('test_xstim_module_applies_field', 'test_comsol_module_applies_potentials',
                 'test_ecp_module_reads_membrane_currents'):
        r = subprocess.run([sys.executable, '-c', _FRESH_PROCESS_CASE, here, name], capture_output=True, text=True,
                           env=env, timeout=600)
        lines = r.stdout.splitlines()
        if r.returncode != 0 or imported not in lines:
            failed.append('{} in a fresh process (exit status {}; this process: {}):\n{}{}'.format(
                name, r.returncode, imported, r.stdout, r.stderr))
        reached.append('cache_efficient=1' in lines and 'cache_efficient_before_restore=0' in lines)
    assert not failed, '\n\n'.join(failed)
    if not all(reached):
        pytest.skip('NEURON did not accept cache_efficient, or did not switch it off again, in a fresh process: '
                    '{}'.format(reached))


def test_nrn_major_version():
    assert biosimulator._nrn_major_version() == int(neuron.__version__.split('.')[0])
